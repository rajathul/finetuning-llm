import json
import logging

from iris_llm.config.template_loader import TemplateLoader, Templates
from iris_llm.metrics import LLMMetric, RAGMetric
from iris_llm.models.base import LLM, LLMMessage, MessageRole

logger = logging.getLogger(__name__)
MAX_TOKENS = 256
PROMETHEUS_PROMPT = """**Context:**
"{context}"

**Question:**
"{question}"

**Reference Answer (Use ONLY for checking facts, NOT style):**
"{reference_answer}"

**Generated Answer (to be evaluated):**
"{generated_answer}"

**Evaluation Rubric:**

1.  **Faithfulness to Context (Score 1-3):** Evaluate if the information in the 'Generated Answer' is accurately supported by the 'Context' relative to the 'Question'. Ignore style.
    * 3: Fully Faithful
    * 2: Partially Faithful
    * 1: Not Faithful

2.  **Coherence / Readability (Score 1-5):** Evaluate the linguistic quality of the 'Generated Answer' itself. Is it well-written, easy to understand, grammatically correct, and fluent? Does it sound natural? **Do NOT compare its style to the 'Reference Answer'.**
    * 5: Excellent (Clear, fluent, grammatical, natural human style)
    * 4: Good (Mostly clear and fluent, minor awkwardness or grammatical slips)
    * 3: Fair (Generally understandable, but contains noticeable errors or awkward phrasing)
    * 2: Poor (Difficult to understand due to significant errors or disfluency)
    * 1: Very Poor (Incoherent, nonsensical)

**Instructions:**
Provide a score for *both* Faithfulness (1-3) and Coherence (1-5). **Also, provide a brief textual `justification` explaining your reasoning for the scores (especially for scores below the maximum).** Output the results in JSON format only like below. Do not include any text before or after the JSON block.

**Output:**
```json
{{
    "faithfulness_score": <score_1_to_3>,
    "coherence_score": <score_1_to_5>,
    "justification": "<Brief textual explanation for the scores>"
}}
```"""
PROMETHEUS_SYSTEM_PROMPT = """You are an AI evaluator assessing answers for a Question-Answering task based on provided text. Evaluate the 'Generated Answer' on two criteria: Faithfulness to Context and Coherence/Readability. Provide numerical scores and **a brief textual justification for your ratings, especially explaining any scores below the maximum.**"""

class PrometheusEval(LLMMetric, RAGMetric):

    def __init__(self, model: LLM):
        LLMMetric.__init__(self, model)
        RAGMetric.__init__(self)
        self._prompt_template = PROMETHEUS_PROMPT
        self._system_prompt = PROMETHEUS_SYSTEM_PROMPT

    @property
    def prometheus_metric(self):
        return self.__prometheus_metric__

    def evaluate(self, context: str, question: str, answer: str,
                 correct_answer: str) -> float:
        user_message = self._prompt_template.replace("{context}", context) \
                                      .replace("{question}", question) \
                                      .replace("{reference_answer}", correct_answer) \
                                      .replace("{generated_answer}", answer)

        messages = [
            LLMMessage(role=MessageRole.SYSTEM, content=self._system_prompt),
            LLMMessage(role=MessageRole.USER, content=user_message),
        ]

        try:
            completion = self.model.chat(messages=messages,
                                         max_tokens=MAX_TOKENS)
            ans = completion.choices[0].message.content
            logger.info("API call successful")
        except Exception as e:
            logger.error(f"Error in OpenAI API call: {e}")
            raise

        try:
            start_index = ans.find("{")
            end_index = ans.rfind("}") + 1
            if start_index == -1 or end_index == -1:
                logger.error(f"Invalid response format: {ans}")
                raise ValueError(f"Invalid response format: {ans}")
            ans = ans[start_index:end_index]
            gen_ans = json.loads(ans)
        except json.JSONDecodeError as e:
            logger.error(f"JSON decoding error: {e}")
            raise

        if 'faithfulness_score' not in gen_ans:
            logger.error(f"Evaluation response missing expected keys: {ans}")
            raise Exception("Error: No Faithfullness Score Found!!")
        if 'coherence_score' not in gen_ans:
            logger.error(f"Evaluation response missing expected keys: {ans}")
            raise Exception("Error: No Coherence Score Found!!")

        try:
            faithfulness_score = int(gen_ans['faithfulness_score'])
        except ValueError:
            logger.error(
                f"Invalid faithfulness score: {gen_ans['faithfulness_score']}")
            raise
        try:
            coherence_score = int(gen_ans['coherence_score'])
        except ValueError:
            logger.error(
                f"Invalid coherence score: {gen_ans['coherence_score']}")
            raise

        if self.__prometheus_metric__ == "faithfulness":
            return faithfulness_score
        elif self.__prometheus_metric__ == "coherence":
            return coherence_score


class PrometheusFaithfulness(PrometheusEval):

    def __init__(self, model: LLM):
        super().__init__(model)
        self.__prometheus_metric__ = "faithfulness"


class PrometheusCoherence(PrometheusEval):

    def __init__(self, model: LLM):
        super().__init__(model)
        self.__prometheus_metric__ = "coherence"
