# How to run a fair experiment

It is easy to see what you hope to see in a model's replies. These steps protect you and the user from that.

1. **Ask one question.** "Does the MLP of layer 10 matter for arithmetic?" can be tested. "Can I make it smarter?" can't.
2. **Measure first.** Get the `score` of the model as it is, and its replies to three to five prompts. Without a baseline there is nothing to compare with.
3. **Change one thing.** With two changes at once you can't tell which one did it.
4. **Compare like with like.** Use the same prompts, seed and temperature. `chat` with `which` set to `both` does that for you. At temperature 0 the model always picks its likeliest word, so luck plays no part.
5. **Score and read.** The score is one number for ordinary text. It misses changes of style, and it misses skills that the test texts don't need. Replies show those, but a few replies prove little.
6. **Repeat.** For `noise` and `random_zero`, try at least three seeds. For replies at a temperature above 0, too. If the results differ as much between seeds as between versions, you have found nothing yet.
7. **Add a control.** If scaling layer 10 changes the replies, do the same to layer 3. If that has the same effect, layer 10 isn't special.
8. **Report honestly.** Say what you changed, how you measured it, how often you repeated it, and what you don't know.

## Reading the scores

Perplexity says how many word pieces the model was torn between, on average. Lower is better, and 1 would be always certain and right.

- Compare scores only if their `texts` code is the same.
- Don't compare the scores of two different models. They may cut text into different pieces.
- As a rule of thumb, a change of 1% or less is small. Don't build a story on it.
- `loss` is the same measurement on another scale. In `rank_layers`, a rise of 0.01 means 1% more confused, and a rise of 1 means 2.7 times as confused.

The built-in texts are few and short, so that the test is quick. A good score there doesn't mean that the model is good at everything.

## Useful experiments

- **Which layers matter?** `rank_layers`, then turn the least important one down and check with `chat`. It works with Llama, Qwen, Mistral, Phi-3 and SmolLM models. On Qwen2.5-0.5B, skipping layer 11 hardly mattered.
- **How much can be pruned?** `sweep` with `prune` on `*.mlp.*.weight`. Look for the strength where the perplexity starts to climb.
- **Which numbers matter?** The same share with `prune` and with `random_zero`.
- **Attention or MLP?** Scale `o_proj` to 0 in one layer, undo, then do the same to `down_proj`.

`sweep` keeps nothing, so there is nothing to undo afterwards.
