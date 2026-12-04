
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

## ALgorithm explanation

## Design decisions

## Performance  analysis

## Challenges faced
Write the regex in a simple concise form. Was adjusted with more prompte lines.

## Testing strategy
There is 2 level of testing: 
_ Unit test : Is the programm working well. How does it respond to a false model, how quick it is extera.
_ Real model Evaluation: What is the performance of the model. On wich function. 

## Resources
Hugging Face : https://huggingface.co/docs/transformers/main/chat_extras?utm_source=chatgpt.com

Function Calling: https://github.com/QwenLM/Qwen3/blob/main/docs/source/framework/function_call.md?utm_source=chatgpt.com
