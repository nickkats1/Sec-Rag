TRIPLE_PROMPT = (
    "Extract the factual relationships stated in the passage below from an SEC 10-K "
    "filing. Reply with a JSON list of objects, each holding exactly the "
    'keys "subject", "relation" and "object". Use the wording of the passage. '
    "Reply with an empty list if it states no relationships.\n\n"
    "Passage:\n{text}\n\n"
    "JSON:"
)

GOLDEN_PROMPT = (
    "Below is a company's SEC 10-K filing, split into chunks.\n\n"
    "{filing}\n\n"
    "Write {n_questions} question and answer pairs for testing a retrieval system "
    "over this filing and filings from other companies.\n"
    "- Each question must be fully answered by exactly one chunk. Skip facts that "
    "are repeated in other chunks.\n"
    "- Each question must make sense on its own, so name the company, and the fiscal "
    "year where it matters. Do not mention chunks or the filing's layout.\n"
    "- Word questions the way an analyst would ask them, without copying the "
    "sentence that answers them.\n"
    "- Spread the questions across the business, risk factors, legal proceedings, "
    "management's discussion, financial statements and notes.\n"
    "- Keep answers short and complete, with units for any figure.\n"
    "- Set chunk_id to the id of the chunk holding the answer, and quote to the text "
    "in that chunk which proves it, copied exactly."
)

FAITHFULNESS_PROMPT = (
    "Break the answer into its factual claims and decide whether the context supports "
    "each one. Use only the context, not your own knowledge. A statement that the "
    "answer is unknown is not a claim.\n\n"
    "Context:\n{context}\n\n"
    "Answer:\n{answer}"
)

RELEVANCE_PROMPT = (
    "Judge whether the answer addresses the question. Do not judge whether it is "
    "true. Give a brief reason and a score from 0.0 (does not address it) to 1.0 "
    "(fully addresses it).\n\n"
    "Question:\n{question}\n\n"
    "Answer:\n{answer}"
)

CORRECTNESS_PROMPT = (
    "Judge whether the answer gives the same facts as the reference answer. Wording, "
    "rounding and extra detail that does not contradict the reference are fine. Give "
    "a brief reason and a score from 0.0 (wrong or missing) to 1.0 (fully correct)."
    "\n\n"
    "Question:\n{question}\n\n"
    "Reference answer:\n{reference}\n\n"
    "Answer:\n{answer}"
)
