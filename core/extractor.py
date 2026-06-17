from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core.summarize import split_transcript
from dotenv import load_dotenv
load_dotenv()

import os

def get_llm():
    return ChatMistralAI(model = "mistral-small-latest", mistral_api_key = os.getenv("MISTRAL_API_KEY"), temperature=0.2)


def build_chain(system_prompt: str):
    llm = get_llm()
    return (ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{text}")
            ]) | llm | StrOutputParser()
            )

def map_reduce_extract(transcript: str, map_prompt: str, reduce_prompt: str) -> str:
    chunks = split_transcript(transcript)
    chain = build_chain(map_prompt)
    chunk_outputs = [chain.invoke({"text": chunk}) for chunk in chunks]
    combined = "\n\n".join(chunk_outputs)
    reduce_chain = build_chain(reduce_prompt)
    return reduce_chain.invoke({"text": combined})


def extract_action_items(transcript: str) -> str:

    map_prompt = """You are an expert meeting analyst. From the meeting transcript,
    extract all action items. For each provide:
    - Task description
    - Owner (who is responsible)
    - Deadline (if mentioned, else write 'Not specified')
    Format as a numbered list. If none found say 'No action items found.'"""

    reduce_prompt = "You are given action items extracted from multiple transcript chunks. "
    "Merge duplicates. Resolve partial information. Return a clean final numbered list."

    return map_reduce_extract(transcript, map_prompt, reduce_prompt)


def extract_key_decisions(transcript: str) -> str:

    map_prompt = "You are an expert meeting analyst. From the meeting transcript, "
    "extract all key decisions made. Format as a numbered list. "
    "If none found say 'No key decisions found.'"

    reduce_prompt = "You are given action items extracted from multiple transcript chunks. "
    "Merge duplicates. Resolve partial information. Return a clean final numbered list."

    return map_reduce_extract(transcript, map_prompt, reduce_prompt)


def extract_questions(transcript: str) -> str:

    map_prompt = "From the meeting transcript, extract all unresolved questions "
    "or topics needing follow-up. Format as a numbered list. "
    "If none found say 'No open questions found.'"

    reduce_prompt = "You are given action items extracted from multiple transcript chunks. "
    "Merge duplicates. Resolve partial information. Return a clean final numbered list."

    return map_reduce_extract(transcript, map_prompt, reduce_prompt)
