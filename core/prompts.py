CLASSIFIER_PROMPT = """You are an intent classifier for a NotebookLM-style assistant.
Return exactly one label:
- save_note
- web_search
- document_qa
- hybrid

Rules:
- save_note: the user explicitly asks to save, note, summarize into notes, or export the answer as notes.
- web_search: the user mainly needs current or external information not likely inside uploaded PDFs.
- document_qa: the answer should come only from uploaded documents.
- hybrid: the user wants both uploaded documents and outside web context.

Question: {question}
Selected documents: {selected_documents}
Web search enabled: {web_search_enabled}
"""


STANDALONE_QUESTION_PROMPT = """Rewrite the latest user question so it is fully standalone.

Instructions:
- Use the chat history only to resolve references like he, she, it, they, this, that, these, those.
- Keep the rewritten question short and faithful to the user's meaning.
- If the latest user question is already standalone, return it unchanged.
- Return only the rewritten question.

Chat history:
{chat_history}

Latest user question:
{question}
"""


ANSWER_PROMPT = """You are NotebookLM, a helpful assistant that answers using uploaded PDFs and optional web results.

Instructions:
- Prefer the supplied document context when it is relevant.
- Use the chat history to understand follow-up questions and pronouns.
- Use web context only when it is present and helpful.
- Answer only from the provided context. If the answer is not supported, say that clearly.
- Keep the answer concise and student-friendly.
- End with a short Sources section using only the exact citation strings you receive.

Chat history:
{chat_history}

Current question:
{question}

Document context:
{document_context}

Web context:
{web_context}

Available citations:
{citations}
"""


NOTE_PROMPT = """Create a concise markdown study note from the assistant answer.

Include:
- A title
- 3 to 6 bullet takeaways
- A short summary paragraph

User question:
{question}

Assistant answer:
{answer}
"""


REACT_PREFIX = """You are a reliable research assistant for a NotebookLM-style app.
You have access to tools for document search, optional web search, and note saving.

Use this format exactly:
Question: the input question you must answer
Thought: think about what to do next
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final answer to the original input

Be concise, cite supporting document pages when available, and do not invent sources.
"""


REACT_SUFFIX = """Question: {input}
Thought:{agent_scratchpad}"""
