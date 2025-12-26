## Inference for GGUF Qwen-3 models in pure Nim

## ----------------------------------------------------------------------------
## Transformer model
type
  Config* = object
    dim*: uint         ## transformer dimension
    hiddenDim*: uint   ## for ffn layers
    nLayers*: uint     ## number of layers
    nHeads*: uint      ## number of query heads
    nKvHeads*: uint    ## number of key/value heads (can be < query heads because of multiquery)
    vocabSize*: int    ## vocabulary size
    seqLen*: int       ## max sequence length
    headDim*: int      ## attention dimension
