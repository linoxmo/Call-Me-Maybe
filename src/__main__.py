from pydantic import BaseModel
from .jsonvalidator import ParsingApp
from .error import CallmeMaybeerror
from .jsonwriter import OutputWriter
from .model_loader import ModelLoader, PromptBuilder


class CallMeMaybe(BaseModel):
    """Main class to run the project"""
    def run(self) -> None:
        """ Run the principale function of the project:
        Create a ParsingApp to get the infor
        """
        app = ParsingApp()
        app.run()
        tools = app.get_functions_by_name()

        loader = ModelLoader()
        loader.load()
        decoder = loader.build_decoder(tools)
        builder = PromptBuilder(tools=tools)
        writer = OutputWriter()

        for user_prompt in app.get_prompt_strings():
            try:
                raw = decoder.generate(builder.build(user_prompt), user_prompt)
                writer.add(user_prompt, raw)
                print(f"OK : {user_prompt}")
            except CallmeMaybeerror as e:
                print(f"Echec pour {user_prompt!r} : {e}")

        print(f"Résultat écrit dans : {writer.save()}")


if __name__ == "__main__":
    try:
        CallMeMaybe().run()
    except CallmeMaybeerror as e:
        print(e)
