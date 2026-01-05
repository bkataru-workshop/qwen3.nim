## Inference for GGUF Qwen-3 models in pure Nim

import std/memfiles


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

  mapNext(wcls, p.vocabSize * p.dim) # last layer in the TR
  mapNext(rmsFinalWeight, p.dim)
  mapNext(tokenEmbeddingTable, p.vocabSize * p.dim)
  mapNext(wk, p.dim * (p.nKvHeads * p.headDim))
  mapNext(wkNorm, p.headDim)
  mapNext(rmsAttWeight, p.dim)
  mapNext(wo, (p.nHeads * p.headDim) * p.dim)
  mapNext(wq, p.dim * (p.nHeads * p.headDim))
