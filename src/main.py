from llm_sdk import Small_LLM_Model



if __name__ == '__main__':
    llm = Small_LLM_Model("Qwen/Qwen3-0.6B")
    print("Model Charged")
    ids = llm.encode("What is the sum of 2 and 3?")
    print("Tokens :", ids[0].tolist())
    logits = llm.get_logits_from_input_ids(ids)
    print(f"Taille du vocabulaire : {len(logits)}")
    best_id = max(range(len(logits)), key=logits.__getitem__)
    print(f"Token le plus probable : {best_id} -> {llm.decode([best_id])!r}")
    print("Décodé :", llm.decode(ids[0]))
    