TRUE_FALSE_GENERATION_TURN1 = """Please answer true or false based on the context, think step by step, and finally, to teach the small model how to answer similar questions, list the key information that needs to be searched for in the text, one point at a time, to ensure the small model can form a complete reasoning chain.
Context:
{context}
Question:
{question}"""

GENERATION_TURN2 = """What I hope you provide here is general guidance that can help the small model solve similar reasoning problems, rather than just addressing the specific scenario and problem at hand. Additionally, summarize the current task type and give it a name.
Return only these two sections, without analysis, deliberation, or meta-comments:
Task Category: <general category>
Task Guidance: <at most 8 concise, general, step-by-step instructions; do not
include the answer or source-specific details from the source question>

Previous response:
{turn1_response}"""

ANSWER_INSTRUCTION = "Answer the question based on the context. Think step by step. The final line must be exactly ANSWER: true or ANSWER: false. Never output a bracketed list such as [true, false]."

GENERATION_RETRY_SUFFIX = """\n\nYour previous response failed validation. Provide only a concise final response and follow the original output requirements exactly, including all required fields. Do not show deliberation, repeat the task, or include meta-comments."""
