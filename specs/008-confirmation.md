# 008 Asking before acting

**Goal.** Never save something about the shopper, or filter by a brand, on the strength of a guess.

**Why.** The best local model still misreads about 3 in 10 indirect messages, and some misreadings reverse the meaning ("Eastmark or Cinderpeak, nobody else" was read as avoiding Cinderpeak). A model's own confidence is not a reliable signal, so doubt is decided by code.

- **ASK-1** A lasting preference stated in chat is saved only after the shopper says yes. The question names exactly what would be saved and what it would replace. Direct commands ("forget my size", "forget everything") take effect at once.
- **ASK-2** Until then, and also after a no, the statement applies for the rest of the visit, in every category it covers. It is never described as a saved preference.
- **ASK-3** A brand reading is uncertain when the LLM and the rules read the message's brands differently, or when only the rules read it and they did not understand the whole message. An uncertain brand is not applied. The assistant asks about it before searching, then continues with the original request.
- **ASK-4** Answers are read by code, never by the LLM. "No leather" is not a no, and "ok, show me boots" is not a yes. A qualified yes ("yes but not wool") saves nothing. Words after a clear answer are handled as the next message.
- **ASK-5** One question at a time. A question that is ignored counts as a no and is not repeated unless the shopper says the thing again. If an uncertain brand was ignored, the reply says it was not applied.
- **ASK-6** Nothing is asked when it would change nothing, such as dropping a brand filter that is not set, or about saving when shopping for someone else.
- **ASK-7** "Just this time" applies a brand to the current search without saving it.
