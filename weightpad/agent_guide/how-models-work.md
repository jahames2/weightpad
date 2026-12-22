# How small language models work

A language model does one thing: it reads some text and gives every possible next word piece a score. To write a reply it picks one, adds it to the text, and starts again.

Everything it learned is stored in tables of numbers, called tensors or weights. WeightPad shows and edits those tables. The names below are those of Llama, Qwen, Mistral and SmolLM models. Others, such as GPT-2, use different names for much the same ideas.

## Tokens

Text is first cut into tokens: short words, parts of words, spaces and signs. Each has a number. One token is roughly three quarters of an English word.

## Embeddings: `model.embed_tokens.weight`

One row per token. Row 500 is a list of some hundred to a few thousand numbers that stands for token 500. Tokens that are used in similar ways tend to have similar rows. This list, the hidden state, then travels through all the layers.

## Layers: `model.layers.0`, `model.layers.1`, …

Small models often have some 15 to 35 layers with the same shape but different numbers. Each layer looks at the hidden state and adds something to it. It adds rather than replaces, so a model often survives losing one layer. On Qwen2.5-0.5B, skipping layer 11 hardly mattered. Other layers matter a lot.

Early layers tend to deal with spelling and word pieces, middle layers with meaning, and late layers with choosing the next word. That is a tendency, not a rule: measure it with `rank_layers`.

### Attention: `self_attn`

Attention lets a token look at itself and at earlier tokens, and copy information from them.

- `q_proj` (query): what this token is looking for.
- `k_proj` (key): what each of those tokens offers.
- `v_proj` (value): what is passed on when query and key match.
- `o_proj` (output): mixes the results back into the hidden state.

The work is split over several heads, which look at different things at once. A block of neighbouring rows in `q_proj`, and of columns in `o_proj`, belongs to one head. In many models several heads share the same rows of `k_proj` and `v_proj`.

### MLP: `mlp`

The MLP works on each token by itself. Much of what a model seems to know is thought to sit here, and in most models it holds most of a layer's numbers.

- `up_proj` stretches the hidden state to a larger size.
- `gate_proj` decides which of those larger features are switched on.
- `down_proj` squeezes the result back and adds it to the hidden state.

### Norms: `input_layernorm`, `post_attention_layernorm`

Short lists of numbers that keep the hidden state at a steady size, like a volume control. They are tiny but often sensitive: a change here reaches everything that passes through. Some models have more norms, or place them differently.

## Output: `model.norm` and `lm_head.weight`

After the last layer, a final norm and one large table turn the hidden state into a score for every token. In many small models this table is the embedding table, used a second time. `lm_head.weight` is then missing from the list, and editing the embeddings changes both ends of the model.

## What single numbers mean

Usually almost nothing. Knowledge seems to be spread over many numbers, and changing one of a hundred million mostly has no visible effect. That is why most useful edits change a whole table, a row, a head or a layer.

There are striking exceptions. On Qwen2.5-0.5B, setting one single number in layer 2 to 0 made the model 3.8 times as confused. So measure even a tiny edit.
