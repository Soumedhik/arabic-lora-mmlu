"""How a multiple-choice question is shown to the model.

Every evaluation (generation, log-probability, circular) and the MCQ training data use these functions,
so a question looks exactly the same in training and in testing.
"""
LETTERS = "ABCDE"

# Instruction in the question's language. Option letters are Latin (A-E) in both, so parsing is the same.
TEMPLATES = {
    "arabicmmlu": "{context}السؤال: {question}\n{options}\n\nأجب بحرف الإجابة الصحيحة فقط ({letters}).",
    "exams_ar": "{context}السؤال: {question}\n{options}\n\nأجب بحرف الإجابة الصحيحة فقط ({letters}).",
    "mmlu": "{context}Question: {question}\n{options}\n\nAnswer with the letter of the correct option only ({letters}).",
}
OR = {"arabicmmlu": " أو ", "exams_ar": " أو ", "mmlu": " or "}


def user_message(bench: str, row: dict) -> str:
    """One question with its lettered options, e.g. 'Question: ...\\nA. ...\\nB. ...\\n\\nAnswer with ... (A, B or C).'"""
    letters = LETTERS[: len(row["options"])]
    options = "\n".join(f"{l}. {o}" for l, o in zip(letters, row["options"]))
    context = f"{row['context']}\n\n" if row["context"] else ""
    shown = ", ".join(letters[:-1]) + OR[bench] + letters[-1]
    return TEMPLATES[bench].format(context=context, question=row["question"], options=options, letters=shown)


def messages(bench: str, row: dict, shots: list[dict]) -> list[dict]:
    """Chat turns: each few-shot example is a user question + assistant letter, then the test question."""
    msgs = []
    for ex in shots:
        msgs.append({"role": "user", "content": user_message(bench, ex)})
        msgs.append({"role": "assistant", "content": ex["gold"]})
    msgs.append({"role": "user", "content": user_message(bench, row)})
    return msgs


def encode(tok, bench: str, row: dict, shots: list[dict]) -> list[int]:
    """Token ids of the chat prompt. The template already adds BOS, so no extra special tokens."""
    text = tok.apply_chat_template(messages(bench, row, shots), tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def rotate(row: dict, j: int) -> dict:
    """Circular evaluation: shift the options left by j (option j becomes A); the gold letter moves with its option.

    Over the rotations j = 0 .. K-1 the correct answer sits under every letter exactly once, so a model that
    always answers 'A' is right in exactly one of the K rotations.
    """
    gold = (LETTERS.index(row["gold"]) - j) % len(row["options"])
    return {**row, "options": row["options"][j:] + row["options"][:j], "gold": LETTERS[gold]}
