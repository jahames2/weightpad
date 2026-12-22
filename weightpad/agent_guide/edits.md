# What each edit does

Edits are applied in order, each on top of the ones before. "Tensor" means one table of numbers. In `targets`, `*` stands for any text: `model.layers.5.mlp.*` is the whole MLP of layer 5, and `*.mlp.down_proj.weight` is one table from every layer.

What to expect depends on the model. The remarks below are rules of thumb, so measure.

Give each edit only the fields it uses. WeightPad refuses the others, such as `ranges` on a `scale`.

## scale

Multiplies every number by `factor`. 1 changes nothing, 0 makes every number 0, and a negative number also flips every sign.

- `o_proj` and `down_proj` are the last tables of a layer's attention and of its MLP. Scaling one makes what that part adds weaker or stronger, which is the cleanest way to turn a layer up or down.
- 0.8 to 1.2 on one layer is usually mild. The same on all layers usually does far more.

## prune

Sets the smallest `fraction` of each tensor's numbers to 0, whatever their sign. Small numbers usually matter least, so this tends to be the gentlest way to remove numbers. For a sense of scale: 0.2 across all MLP tables made Qwen2.5-0.5B 16% more confused. Past some point the score usually gets worse quickly; `sweep` helps to find that point.

Pruning doesn't make the file smaller or the model faster. The zeros are still stored.

## random_zero

Sets a random `fraction` to 0. It usually hurts far more than pruning the same share, because large numbers go too. That makes it a good comparison: it shows how much it matters which numbers you remove. The same `seed` picks the same numbers only for the same list of `targets` in the same order: with another table in front, a table gets other picks.

## noise

Adds random noise. `strength` is relative to the tensor's own spread: 0.1 is often mild, 1 is about as large as the numbers themselves. It shows how exact the numbers have to be. As with `random_zero`, the same `seed` repeats the noise only for the same `targets`. Use several seeds before you conclude anything.

Where the noise goes can matter more than how much there is. Measured on SmolLM2-360M: noise of strength 0.3 in the first four layers made it 27 times as confused, the same in the last four 1.6 times.

## fill

Sets every number to `value`. Filling every `o_proj` and `down_proj` tensor of a layer with 0 skips that layer completely.

## cells

Changes only some cells of one tensor: `set` them to `value`, `scale` them by `value`, or `restore` them. A range is [first row, end row, first column, end column], counted from 0, and the ends aren't included. `[[0, 1, 0, 32]]` is the first 32 cells of the first row.

Use this for a single row, such as one token in the embedding table, or for one attention head.

## restore

Puts the original numbers back in the named tensors, as a new edit on top. To take back only your last step, use `undo`.

## What usually breaks a model

- A large change to a norm.
- Large changes to the embedding table.
- Scaling many layers at once, because the effects build on each other.
- Noise with a strength near 1, above all in the first layers.

Small changes can do it too. Measured on Qwen2.5-0.5B: one single number in layer 2 set to 0 made the model 3.8 times as confused.

A badly damaged model often repeats itself, writes nonsense or writes nothing. If `score` says `broken`, the test ran off to infinity or to something that isn't a number, so there is no score. That can happen while every number in the tensors is still an ordinary one: `broken_numbers` in `tensor_stats` tells you. Undo the last edit either way.
