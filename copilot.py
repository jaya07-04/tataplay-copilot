import os
import pandas as pd
from llm_client import LLMClient


class TataPlayCopilot:
    def __init__(self, data_dir: str = "data", outputs_dir: str = "outputs", model: str = "gpt-4o-mini"):
        self.data_dir = data_dir
        self.outputs_dir = outputs_dir
        self.client = LLMClient(model=model)
        self.tables = self._load_available_tables()

    def _load_available_tables(self) -> dict:
        loaded = {}
        for folder in (self.data_dir, self.outputs_dir):
            if os.path.isdir(folder):
                for fname in sorted(os.listdir(folder)):
                    if fname.endswith(".csv"):
                        path = os.path.join(folder, fname)
                        try:
                            loaded[fname] = pd.read_csv(path)
                        except Exception:
                            pass
        return loaded

    def ask(self, question: str) -> str:
        context_parts = []
        for name, df in list(self.tables.items())[:5]:
            context_parts.append(f"Table {name} (rows={len(df)}, cols={list(df.columns)}):\n{df.head(3).to_string(index=False)}")
        context = "\n\n".join(context_parts) if context_parts else "No CSV context loaded yet."
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        return self.client.complete(prompt=prompt)


if __name__ == "__main__":
    bot = TataPlayCopilot()
    print("Loaded tables:", list(bot.tables.keys()))
    print(bot.ask("Summarize key retention and engagement insights from the available tables."))
