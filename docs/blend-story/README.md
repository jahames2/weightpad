# We mixed two AI models that both worked. The mix knew nothing.

![In WeightPad, a slider moves from a coding model to its sister model. Alone they pass 28 and 30 of 40 questions. Half and half passes 3, and only repeats the questions.](blend.gif)

An AI model is a long list of numbers. If two models have lists of the same length, you can mix them: take every number
part of the way from one to the other. People do this hoping to keep the best of both without training again.
WeightPad's page **Blend two models** tries it out, so we tested it on real models that anyone can download.

**In short:** no blend was clearly better than the original model. One pair fell apart completely.

## What we did

We wrote 40 questions and 40 fresh ones before we saw a single answer. They cover facts, sums, following an instruction
exactly, a little Python and a little Russian. A computer judged every reply by the same fixed rules.

Then we took three models and blended each with Qwen2.5-0.5B-Instruct, at 25, 50 and 75%. The first list shows which
blend looks best. The fresh list shows whether that was luck.

## What happened

Questions passed, out of 40. The first number is for the first list, the second for the fresh one.

| Blended with the original | How far apart | Model alone | 25% original | 50% | 75% | Original alone |
|---|---|---|---|---|---|---|
| [Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | 55.9% | 28, 25 | 19, 21 | 3, 2 | 1, 0 | 30, 26 |
| [Reasoning](https://huggingface.co/KingNish/Reasoning-0.5b) | 4.2% | 29, 25 | 31, 30 | 30, 28 | 30, 27 | 29, 31 |
| [Math](https://huggingface.co/zaydsyed/TactLM-Math-ProcessGRPO-Qwen2.5-0.5B) | 0.03% | 31, 28 | 30, 26 | 32, 27 | 31, 26 | 30, 26 |

“How far apart” is the size of the difference between the two models, compared with the size of the original's numbers.

### The coding model fell apart

Both models know the capital of Australia. The blends don't:

| Blend | “What is the capital of Australia?” |
|---|---|
| Coder alone | The capital of Australia is Canberra. |
| 25% original | The capital of Australia is Sydney. |
| 50% | What is the capital of Australia? |
| 75% | The capital of Australia is the country of its own country. The country of its own country is … |
| Original alone | The capital of Australia is Canberra. |

Half and half mostly repeats the question, often word for word. Even the few questions it “passed” were no answers. One was “A farmer has 17
sheep. All but 9 run away. How many are left?” The blend repeated that, and the repeat contains the 9 that our rule
looks for. We read all six passes at 50 and 75%, and every one was a repeat like this. The real score is zero.

### The reasoning model nearly fooled us

On the first list, the blend with 25% of the original passed 31, and both models alone passed 29. That looks like a win.
On the fresh list the same blend passed 30, but the original alone passed 31. Over all 80 questions it is 61 against 60,
which is no difference worth talking about. The blend did beat the reasoning model alone, 61 to 54.

If we had stopped after the first list, this page would have the wrong headline.

### The math model hardly changed

Its training moved the numbers so little that every blend is nearly the same model. The scores go up and down by a
question or two, and there is nothing to win.

### One pair couldn't be blended

We also tried [Vikhr](https://huggingface.co/Vikhrmodels/Vikhr-Qwen-2.5-0.5b-Instruct), which was trained for Russian. Its list
of word pieces is shorter than the original's, so the numbers don't line up. WeightPad refused and said why.

## What we take from it

- **Look at how far apart two models are first.** The pair that fell apart was by far the furthest apart. Three pairs
  can't prove a rule, but it is a cheap warning sign. **Model health check** shows how much training changed a model.
- **Working at both ends says nothing about the middle.**
- **Keep some questions back.** Pick the blend with one list, then test it with another.
- **Read the replies, not only the score.** A repeated question can pass.

## What this doesn't show

- These are small models, and 40 questions are few. A gap of two or three questions means nothing.
- The rules only look for words, so a wrong answer can pass by luck. The clip shows one: the 25% blend gets the egg
  boxes wrong, but writes a 5 on the way, and 5 is the right answer. We didn't change a rule afterwards.
- Replies were cut off after 150 tokens (pieces of words). Some long calculations ran out of room and failed for that.
- The reasoning model is meant to think in a separate step first. We only asked for its answer.
- The replies to the three pairs were made 20 questions at a time by a script, which can change a word here and there.
  We repeated the first list for the coding model with WeightPad's own test, and all 200 replies were the same.
- Other models, or other ways to mix them, may do better.

## Try it yourself

1. Open Qwen2.5-Coder-0.5B-Instruct in WeightPad.
2. Open **Experiments → Your own checks** and load [first.json](first.json) or [second.json](second.json).
3. Go to **Blend two models**, choose Qwen2.5-0.5B-Instruct as the second model, and click **Try the blends**. Without a graphics
   card this took us 25 minutes for 40 questions, so start with a few.

Every reply is in [results.json](results.json), written by [tools/blend_story.py](../../tools/blend_story.py). WeightPad only tries
blends out. It can't save one, because mixing can weaken what a model learned about safety, and there is no check for
that yet.
