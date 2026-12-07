from pathlib import Path
from typing import TypeVar, Any
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FilePath,
    RootModel,
    ValidationError
)
from .error import CallmeMaybeerror


T = TypeVar("T", bound=BaseModel)


class PromptItem(BaseModel):
    """ Class that validate a prompt"""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(min_length=1)


class FunctionItem(BaseModel):
    """Class that validate the name of a function"""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]


class PromptFile(RootModel[list[PromptItem]]):
    """ Content of the Prompts : List of PromptItem"""


class FunctionFile(RootModel[list[FunctionItem]]):
    """ Content of FunctionFIle : Lists of FunctionItem"""


class FileLoader(BaseModel):
    """Read a JSON and validate it with asked model"""

    path: FilePath

    def load(self, model: type[T]) -> T:
        """load a model for each type of file"""
        content = self.path.read_text(encoding="utf-8")
        # The method .read_text open read and close the json. Utf-8 is
        # the standart to decode the byte for JSON
        return model.model_validate_json(content)


class ParsingApp(BaseModel):
    """App that validate the input of the json parameters files"""
    path_prompts: Path = Path("data/input/function_calling_tests.json")
    path_function: Path = Path("data/input/functions_definition.json")
    prompts: PromptFile | None = None
    functions: FunctionFile | None = None

    def run(self) -> None:
        """Run the parsing main loop"""
        try:
            self.prompts = FileLoader(path=self.path_prompts).load(PromptFile)
            print("Prompt Json is Loaded and Valid")
            self.functions = FileLoader(
                path=self.path_function).load(FunctionFile)
            print("First prompts is Load and Validate")
        except ValidationError as e:
            raise CallmeMaybeerror(f"Can note validate this Input: {e}") from e
        except (OSError, UnicodeDecodeError) as e:
            raise CallmeMaybeerror(f"Erreur de lecture : {e}") from e

    def get_prompt_strings(self) -> list[str]:
        """Get a list of prompt"""
        if self.prompts is None:
            raise RuntimeError("Appelle run() avant get_prompt_strings().")
        return [item.prompt for item in self.prompts.root]

    def get_functions_by_name(self) -> dict[str, dict[str, Any]]:
        """ Get a list of Functions"""
        if self.functions is None:
            raise RuntimeError("Appelle run() avant get_functions_by_name().")
        return {
            item.name: item.model_dump(exclude={"name"})
            for item in self.functions.root
        }
