from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, Field, PrivateAttr

class ModelTester(BaseModel):
    model_name: str = "Qwen/Qwen3-0.6B"
    max_new_tokens: int = Field(default=20, gt=0)

    _llm: Small_LLM_Model | None = PrivateAttr(default=None)

    def load(self) -> None:
        self._llm = Small_LLM_Model(self.model_name)
        print(f"Model charge : {self.model_name}")

    def _get_llm(self) -> Small_LLM_Model:
        if self._llm is None:
            raise RuntimeError("Call load() before testing the model")
        return self._llm

    def test_encode_decode(self, text: str) -> None:
        llm = self._get_llm()
        ids = llm.encode(text) 
        print("Tokens :", ids[0].tolist())
        print("Decode :", llm decode(ids[0]))

    def test_logits(self, text: str) -> None:
        llm = self._get_llm()
        ids = llm.encode(text)[0].tolist()     # la méthode attend une list[int]
        logits = llm.get_logits_from_input_ids(ids)
        best_id = max(range(len(logits)), key=logits.__getitem__)
        print(f"Taille du vocabulaire : {len(logits)}")
        print(f"Token le plus probable : {best_id} -> {llm.decode([best_id])!r}")

    def generate(self, prompt: str) -> str:
            """Génération gloutonne : à chaque étape, on prend le token au logit maximal."""
            llm = self._get_llm()
            ids = llm.encode(prompt)[0].tolist()
            prompt_len = len(ids)

            for _ in range(self.max_new_tokens):
                logits = llm.get_logits_from_input_ids(ids)
                next_id = max(range(len(logits)), key=logits.__getitem__)
                ids.append(next_id)

            return llm.decode(ids[prompt_len:])



if __name__ == '__main__':
    tester = ModelTester()

    tester.load()
    tester. test_encode_decode("What is the sum of 2 and 2?")
    tester.test_logits("What is the sum of 2 and 3?")
    print(tester.generate("What is the sum of 2 and 3?"))

    