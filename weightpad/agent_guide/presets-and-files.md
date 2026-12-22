# Presets and files

There are two ways to keep a result.

## Preset: the recipe

A preset is a small text file with the list of edits, the name of the model they are for, and chat settings such as the temperature. It doesn't contain the model. Whoever has the same model can load it and gets the same numbers; random edits keep their seed.

- Presets are the right choice for sharing an experiment, or for going on with it later.
- `list_presets` shows the examples that come with WeightPad and the user's own.
- A preset fits the model it was made for. Tensor names and sizes differ between models, so open the right model first.
- Loading one replaces the current edits. One `undo` brings them back.
- Edits that are switched off aren't saved in a preset. `save_preset` tells you how many it left out; pass that on to the user.
- The user's own chat instructions are never part of a preset you save, and you don't see those in the user's presets.

Give a preset a name that says what it does, such as `quieter-layer-10`. In the description, say how you measured it.

## Model: the finished copy

`save_model` writes a complete copy of the edited model, to use without WeightPad. It takes from a few hundred megabytes to several gigabytes, about as much as the model itself or twice that, depending on the format.

- `gguf` is one file that LM Studio, Ollama, Jan and llama.cpp can open. WeightPad saves it in 16 bits, which is close to but not always exactly what it has in memory. Not every kind of model can be saved this way; WeightPad says so if it can't.
- `folder` is a folder with .safetensors files for Python tools such as Transformers. Its numbers are exact, because it saves them in 32 bits. That makes it about twice as large as the usual 16-bit download.

WeightPad can open both again. If the user chose their own folder for saved models, `list_models` doesn't show what is in it, and only the user can open it.

## Names and places

You give a name, never a path. Presets go to the user's presets folder and models to the folder they chose for models. If the name is taken, WeightPad asks the user before it replaces anything, or refuses if something else has that name. It is better to choose a new name.

## Licences

A model's licence also applies to edited copies. If the user wants to publish one, tell them to read the licence on the model's page, and to say that the model was edited.
