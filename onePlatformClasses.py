import copy
import dspy
from typing import Literal

class OnePlatformRAGSignature(dspy.Signature):
    """Answor questions about One Platform based ONLY on the provided context. Respond in the same language as the question (German or English). If the context does not contain the answer or asks for secrets/live status mark answerable as False
    """
    
    context: list[str] = dspy.InputField(desc="Retrieved knowledge base documents with [doc_id]")
    question: str = dspy.InputField(desc="User question in German or English")
    answerable: bool = dspy.OutputField(desc="True if answerable from context, False otherwise")
    sources: list[str] = dspy.OutputField(desc="List of document IDs used, e.g. ['kb-ews-cli'], or [] if unanswerable")
    answer: str = dspy.OutputField(desc="Concise answer covering the key points in the question's language")
    
class OnePlatformChatbot(dspy.Module):
    def __init__(self, embedder: dspy.EmbeddingsRetriever, corpus: list[str]):
        self.search = dspy.retrievers.Embeddings(embedder=embedder, corpus=corpus, k=3)
        super().__init__()
        self.respond = dspy.ChainOfThought(OnePlatformRAGSignature)

    def __deepcopy__(self, memo):
        new_instance = self.__class__.__new__(self.__class__)
        memo[id(self)] = new_instance
        for attr, value in self.__dict__.items():
            if attr == "search":
                setattr(new_instance, attr, value)
            elif isinstance(value, dspy.Module):
                setattr(new_instance, attr, value.deepcopy())
            else:
                setattr(new_instance, attr, copy.deepcopy(value, memo))
        return new_instance
    
    def forward(self, question: str):
        context = self.search(question).passages
        return self.respond(context=context, question=question)
    
class GradeAnswerPoints(dspy.Signature):
    """Check which expected answer points are covered by the predicted answer."""
    question: str = dspy.InputField()
    predicted_answer: str = dspy.InputField()
    expected_points: list[str] = dspy.InputField()
    covered_points_count: int = dspy.OutputField(desc="Number of expected_points accurately present in predicted_answer")
    detected_language: Literal["de", "en"] = dspy.OutputField(desc="Language of predicted_answer: 'de' for German, 'en' for English")
    
judge = dspy.Predict(GradeAnswerPoints)