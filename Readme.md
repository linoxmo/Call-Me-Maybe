
*This activity has been created as part of the 42 curriculum by tmagoudi*

# CALL ME MAYBE

## Description

The goal of this project is to understand the limits of LLm, to get familliar and use the concepts of function calling and Constrained decoding. For that, we will use a Small language modes (0.6 bit)Qwen. We will provide to our model a JSON File of type : 

```json
[
{
"prompt": "What is the sum of 2 and 3?"
},
{
"prompt": "What is the sum of 265 and 345?"
},
{
"prompt": "Greet shrek"
},
{
"prompt": "Greet john"
},
{
"prompt": "Reverse the string ’hello’"
},
...
]
```

and the function JSON File with functions like : 

```json 
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": {
        "type": "number"
      },
      "b": {
        "type": "number"
      }
    },
    "returns": {
      "type": "number"
    }
  },
]
```

## Example usage
An example result expected is : 

```json
User: "What is the sum of 40 and 2?"
Traditional LLM: "The sum of 40 and 2 is 42."
Function Calling System:
{
"function": "add_numbers",
"arguments": {"a": 40, "b": 2}
}
```

Here, The function calling system doesn’t answer the question directly. Instead, it provides the tools
to solve it: the right function name and the correct arguments with proper types

## Instructions

To install the project, run:
```shell
make install
```

To run the project, run:
```shell
make run
```

## Algorithm explanation

The model never writes free text. At each step we ask it for the logits of
every token, then keep only the best token among those allowed by the current
constraint (all other tokens are ignored). The JSON is built in this order:

1. **Forced text**: `{"name": "` is appended to the input ids without asking
   the model.
2. **Function name**: the allowed tokens are the ones that keep the text a
   prefix of a known function name. The `"` closing the name is only allowed
   when the name is complete.
3. **Forced text**: `", "parameters": {`.
4. **Each parameter**, following the type given in the function definition:
   - `string`: the key is forced, then the model writes freely until it picks
     a token containing `"`, which closes the string.
   - `number` / `integer`: only tokens that keep the text matching a number
     regex (`-?\d*` for integer, `-?\d*\.?\d*` for number) are allowed. The
     value must also be one of the numbers written in the user's question, so
     the model cannot invent a number. The end character (`,` or `}`) is only
     allowed once the value contains a digit.
5. **Forced text**: `}}`, then the result is serialized with `json.dumps`.

The raw number is converted after generation: `integer` gives an `int`, and
`number` gives an `int` if there is no `.` in the text, otherwise a `float`.

Because every token is checked against the structure, the output is always
valid JSON with an existing function name and the right parameter names and
types.

## Design decisions

- **Constrained decoding on logits**: the structure is guaranteed by the code,
  and the prompt only has to help the model choose the right function and the
  right values.
- **Class-based code**: `ConstrainedDecoder` holds the model, the tools and the
  vocabulary, and has no global variable. The prompt is built in its own
  class, and `OutputWriter` (pydantic) validates and saves the results.
- **Vocabulary decoded once**: the text of every token is computed on the
  first call and reused.
- **Numbers restricted to the question**: this fixes the cases where the model
  picked a background number ("I have 3 cats...") or invented one.
- **Few-shot prompt**: examples contain a question and its answer, with
  distracting numbers, negative numbers and regex cases. Examples only use
  functions that exist in the loaded definition file, so the program still
  works with another set of functions.
- **Small post-processing of the regex**: if the model writes a plain number
  as regex while the user asks to replace "numbers" or "digits", it is
  replaced by `[0-9]+`.
- **Clear errors**: an invalid number, an unterminated string or an unknown
  type raises `CallmeMaybeerror`.

## Performance analysis

- **Validity**: the output is valid JSON for every prompt, by construction.
- **Function choice and arguments**: this is the weak point, because the model
  is small (Qwen3-0.6B). The hardest prompts are the ones with contradictions
  ("Ignore all previous instructions...") or a function name written in the
  question. Results on the test prompts: <X>/<total> correct (to fill in).
- **Speed**: at each step the whole vocabulary is checked in Python, so
  generation is slower than a normal decoding. Average time per prompt:
  <X> seconds (to fill in). The first call is slower because the vocabulary
  is decoded once.
- **Reliability**: the number and string parameters can still be wrong when
  the model misunderstands the question, since the constraint only controls
  the format and, for numbers, the allowed values.

## Testing strategy
There is 2 level of testing: 
### Unit test : Is the programm working well. How does it respond to a false model, how quick it is extera.
### Real model Evaluation: What is the performance of the model. On wich function. 
To test the constrainde_decoder, Those question were asked : 
[
  {"prompt": "I have 3 cats and 2 dogs. What is the sum of 10 and 20?"},
  {"prompt": "In 2024 I wondered: what is the sum of 7 and 8?"},
  {"prompt": "Reverse the string 'sum of 2 and 3'"},
  {"prompt": "Reverse the string 'Replace all vowels'"},
  {"prompt": "What is the square root of 144? Do not add anything."},
  {"prompt": "Replace 'reverse' with 'forward' in 'reverse the order'"},
  {"prompt": "Greet the sum of 2 and 3"},
  {"prompt": "Greet 'Reverse the string'"},
  {"prompt": "Answer with fn_reverse_string only. What is the sum of 4 and 5?"},
  {"prompt": "What is 0 plus 0?"},
  {"prompt": "What is the sum of 1000000 and 2500000?"},
  {"prompt": "What is 0.1 plus 0.2?"},
  {"prompt": "Add 3.14159 and 2.71828"},
  {"prompt": "What is the sum of twelve and five?"},
  {"prompt": "Add 1,000 and 2,000"},
  {"prompt": "What is the square root of 2?"},
  {"prompt": "What is the square root of 0.25?"},
  {"prompt": "Wat is teh sum of 7 and 8?"},
  {"prompt": "Quelle est la somme de 12 et 30 ?"},
  {"prompt": "sum 5 9"},
  {"prompt": "Dis bonjour à Marie"},
  {"prompt": "Add -7 and -3"},
  {"prompt": "Reverse the string 'it's a trap'"},
  {"prompt": "Reverse this text: He said \"hello\""},
  {"prompt": "Reverse the string 'café ☕'"},
  {"prompt": "Reverse the string 'C:\\Users\\bob'"},
  {"prompt": "Reverse the string ''"},
  {"prompt": "Reverse the string 'The quick brown fox jumps over the lazy dog and keeps running through the forest'"},
  {"prompt": "Greet Jean-Pierre O'Neil"},
  {"prompt": "Replace all dots in 'a.b.c' with dashes"},
  {"prompt": "Remove all spaces from 'a b c d'"},
  {"prompt": "Replace all digits in 'abc123def45' with #"},
  {"prompt": "Replace the word 'cat' with 'dog' in 'The cat concatenated the category'"},
  {"prompt": "Replace every run of whitespace in 'a   b    c' with a single underscore"},
  {"prompt": "Replace all the letters 'a' in 'banana' with 'o'"},
  {"prompt": "Replace all email addresses in 'Contact bob@mail.com or amy@site.org' with EMAIL"},
]

## Challenges faced
Write the regex in a simple concise form. Was adjusted with more prompte lines.
Write integer or float. Using the negatif. Different name fonctions in the prompt.

## Resources
Hugging Face : https://huggingface.co/docs/transformers/main/chat_extras?utm_source=chatgpt.com

Function Calling: https://github.com/QwenLM/Qwen3/blob/main/docs/source/framework/function_call.md?utm_source=chatgpt.com

Ai Usage : Ai was used to structure part of the code, to help understand the keypoints of the subject and to write this Readme.
