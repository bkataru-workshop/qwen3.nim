## Inference for GGUF Qwen-3 models in pure Nim

import std/memfiles
import std/strutils

## ----------------------------------------------------------------------------
## Transformer model
type
  Config* = object
    dim*: uint         ## transformer dimension
    hiddenDim*: uint   ## for ffn layers
    nLayers*: uint     ## number of layers
    nHeads*: uint      ## number of query heads
    nKvHeads*: uint    ## number of key/value heads (can be < query heads because of multiquery)
    vocabSize*: uint    ## vocabulary size
    seqLen*: uint       ## max sequence length
    headDim*: uint      ## attention dimension

  TransformerWeights* = object
    ## token embedding table
    tokenEmbeddingTable*: ptr UncheckedArray[float32] ## (vocab_size, dim)
    ## weights for rmsnorms in each layer
    rmsAttWeight*: ptr UncheckedArray[float32] ## (layer, dim)
    rmsFfnWeight*: ptr UncheckedArray[float32] ## (layer, dim)
    ## weights for matmuls
    wq*: ptr UncheckedArray[float32] ## (layer, dim, n_heads * head_dim)
    wk*: ptr UncheckedArray[float32] ## (layer, dim, n_kv_heads * head_dim)
    wv*: ptr UncheckedArray[float32] ## (layer, dim, n_kv_heads * head_dim)
    wo*: ptr UncheckedArray[float32] ## (layer, n_heads * head_dim, dim)
    wqNorm*: ptr UncheckedArray[float32] ## (layer, head_dim)
    wkNorm*: ptr UncheckedArray[float32] ## (layer, head_dim)
    ## weights for ffn. w1 = up, w3 = gate, w2 = down
    w1*: ptr UncheckedArray[float32] ## (layer, dim, hidden_dim)
    w2*: ptr UncheckedArray[float32] ## (layer, hidden_dim, dim)
    w3*: ptr UncheckedArray[float32] ## (layer, dim, hidden_dim)
    ## final rmsnorm
    rmsFinalWeight*: ptr UncheckedArray[float32] ## (dim,)
    ## Same as token_embedding_table. GGUF has the final layer anyway
    wcls*: ptr UncheckedArray[float32]

  RunState* = object
    ## current wave of activations
    x*: ptr UncheckedArray[float32] ## activation at current time stamp (dim,)
    xb*: ptr UncheckedArray[float32] ## buffer (dim,)
    xb2*: ptr UncheckedArray[float32] ## an additional buffer just for convenience (dim,)
    xb3*: ptr UncheckedArray[float32] ## an additional buffer just for convenience (att_head_dim,)
    hb*: ptr UncheckedArray[float32] ## buffer for hidden dimension in the ffn (hidden_dim,)
    hb2*: ptr UncheckedArray[float32] ## buffer for hidden dimension in the ffn (hidden_dim,)
    q*: ptr UncheckedArray[float32] ## query (att_head_dim,)
    k*: ptr UncheckedArray[float32] ## key (dim,)
    v*: ptr UncheckedArray[float32] ## value (dim,)
    att*: ptr UncheckedArray[float32] ## buffer for scores/attention values (n_heads, seq_len)
    logits*: ptr UncheckedArray[float32] ## output logits
    ## kv cache
    keyCache*: ptr UncheckedArray[float32] ## (layer, seq_len, dim)
    valueCache*: ptr UncheckedArray[float32] ## (layer, seq_len, dim)

  Transformer* = object
    config*: Config ## the hyperparameters of the architecture (the blueprint)
    weights*: TransformerWeights ## the weights of the model
    state*: RunState ## buffers for the "wave" of activations in the forward pass
    mFile: MemFile ## cross-platform, memory-mapped file abstraction
    fileSize: uint ## size of the checkpoint file in bytes

proc mallocRunState(s: var RunState, p: Config) =
  let attHeadDim = p.nHeads * p.headDim
  let kvDim = p.nKvHeads * p.headDim ## 1024

  # Helper to allocate and cast
  template allocate(size: uint): ptr UncheckedArray[float32] =
    cast[ptr UncheckedArray[float32]](alloc0(cast[int](size) * sizeof(float32)))

  s.x = allocate(p.dim)
  s.xb = allocate(p.dim)
  s.xb2 = allocate(p.dim)
  s.xb3 = allocate(attHeadDim)
  s.hb = allocate(p.hiddenDim)
  s.hb2 = allocate(p.hiddenDim)
  s.q = allocate(attHeadDim)
  s.k = allocate(kvDim)
  s.v = allocate(kvDim)
  s.att = allocate(p.nHeads * p.seqLen)
  s.logits = allocate(p.vocabSize)
  s.keyCache = allocate(p.nLayers * p.seqLen * kvDim)
  s.valueCache = allocate(p.nLayers * p.seqLen * kvDim)

proc freeRunState(s: var RunState) =
  # Manually deallocate pointers
  for p in [s.x, s.xb, s.xb2, s.xb3, s.hb, s.hb2, s.q, s.k, s.v, s.att, s.logits, s.keyCache, s.valueCache]:
    if p != nil: dealloc(p)

# Map GGUF layers to transformer weights
proc memoryMapWeights(w: var TransformerWeights, p: Config, basePtr: pointer) =
  var offset = cast[ByteAddress](basePtr)

  template mapNext(field: untyped, size: uint) =
    w.field = cast[ptr UncheckedArray[float32]](offset)
    offset += cast[int](size) * sizeof(float32)

  mapNext(wcls, p.vocabSize * p.dim) # last layer in TR
  mapNext(rmsFinalWeight, p.dim) # right before the last
  mapNext(tokenEmbeddingTable, p.vocabSize * p.dim) # first layer
  mapNext(wk, p.dim * (p.nKvHeads * p.headDim)) # 1024 x 1024 = dim (1024) x numKvHeads (8) x p.headDim (128)
  mapNext(wkNorm, p.headDim) # headDim (128)
  mapNext(rmsAttWeight, p.dim) # dimension (1024)
  mapNext(wo, (p.nHeads * p.headDim) * p.dim) # attention heads (16) x head dim (128) * dim
  mapNext(wq, p.dim * (p.nHeads * p.headDim))
  mapNext(wqNorm, p.headDim) # headDim (128)
  mapNext(wv, p.dim * (p.nKvHeads * p.headDim)) # equal to wk
  mapNext(w2, p.hiddenDim * p.dim) # ffn.down 3072 * 1024
  mapNext(w3, p.dim * p.hiddenDim) # ffn.gate
  mapNext(rmsFfnWeight, p.dim) # ffn.norm
  mapNext(w1, p.dim * p.hiddenDim) # ffn.up

# load the GGUF config file
proc loadConfig(t: var Transformer) =  
  for line in lines("header.txt"):
    let parts = line.split('=', maxsplit = 1)
    if parts.len() < 2: continue
    let key = parts[0]
    let value = parts[1]

    # Match keys
    case key
    of "QWEN3_EMBEDDING_LENGTH":
      t.config.dim = parseUInt(value)
    of "QWEN3_FEED_FORWARD_LENGTH":
      t.config.hiddenDim = parseUInt(value)
    of "QWEN3_BLOCK_COUNT":
      t.config.nLayers = parseUInt(value)
    of "QWEN3_ATTENTION_HEAD_COUNT":
      t.config.nHeads = parseUInt(value)
    of "QWEN3_ATTENTION_HEAD_COUNT_KV":
      t.config.nKvHeads = parseUInt(value)
    of "QWEN3_CONTEXT_LENGTH":
      t.config.seqLen = parseUInt(value)
    of "QWEN3_ATTENTION_KEY_LENGTH":
      t.config.headDim = parseUInt(value)
    of "TOKENIZER_GGML_TOKENS":
      let lenIdx = value.find("ARRAY_LENGTH=") # handling nested config
      if lenIdx != -1:
        t.config.vocabSize = parseUInt(value[lenIdx + "ARRAY_LENGTH=".len()..^1])

proc newTramsformer*(path: string): Transformer =
  # Open file with mmap
  result.mfile = memfiles.open(path)

  let weightPtr = cast[pointer](cast[ByteAddress](result.mFile.mem) + 5951648)

  loadConfig(result)
  memoryMapWeights(result.weights, result.config, weightPtr)
  mallocRunState(result.state, result.config)

proc `=destroy`*(t: var Transformer) =
  ## Automatically called when Transformer goes out of scope
  freeRunState(t.state)
  if t.mFile.mem != nil:
    t.mFile.close()


# ----------------------------------------------------------------------------
# neural net blocks; the dynamics of the Transformer



when isMainModule:
  import std/unittest

  suite "Transformer Inline Tests":
    test "config load":
      var t = Transformer()
      loadConfig(t)
      echo "loaded config:"
      echo t.config
