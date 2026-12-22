# What editing weights can't do

Be honest about this with the user, before they spend an evening on it.

**It doesn't teach facts.** You can't open a table and write in that the user's cat is called Miso. As far as anyone knows, a fact is spread over many numbers, not stored in one place you could point to. For facts, put them in the prompt.

**It doesn't add skills.** Don't expect an edit here to make a small model better at maths or at a language it hardly knows. What it learned came from training on a huge amount of text.

**It isn't training.** Training shows a model many examples and lets a program work out tiny changes to all the numbers at once. Fine-tuning is the same on a smaller scale. Both are different processes, and this version of WeightPad doesn't do them. If the user wants a model that knows their documents or writes in their style, say that they need fine-tuning, or a tool that puts the documents in the prompt.

**It rarely makes a model better.** Training already tuned the numbers to predict text well. Expect most edits to make it worse, a little or a lot, and some to make it different. A better score on a few short texts can be luck.

**It doesn't make a model smaller or faster.** Zeros take as much room as other numbers.

**It can't be aimed precisely.** The same numbers do many jobs at once. An edit that changes one behaviour usually changes others that nobody was looking at.

**It isn't a way to remove safety behaviour.** WeightPad has no feature for that. Don't look for a way around it.

## What it is good for

- Seeing with your own eyes how a model is built.
- Finding out which parts matter, and how much damage a model can take.
- Changing its character in crude ways: shorter, stranger, more repetitive, less certain.
- Making a version that is the user's own, and being able to say exactly how it differs from the original.
- Learning how to test a claim about a model fairly.

If the user asks for something from the first list, say so kindly, and offer something from the second.
