# 009 Web UI

**Goal.** Use the assistant from a browser on the same computer. The page adds no logic of its own: every decision still comes from the controller ([005](005-conversation.md)).

**Why.** Filters, memory and yes/no questions are easier to check and correct when they can be seen and clicked.

- **WEB-1** The server listens on this computer only. It refuses requests addressed to another host name or sent by another site, because there is no login.
- **WEB-2** The API returns structured data: the words before and after the products, the products, the active filters, and any open question with its possible answers. A message behaves exactly as in the terminal.
- **WEB-3** Every active filter is visible and says where it comes from: this search, this visit, or saved. Removing one repeats the search without it. It never changes saved preferences.
- **WEB-4** The page lists what is saved, in the shopper's own words, apart from what applies only to this visit. Each can be removed at once, and everything can be permanently deleted after a confirmation.
- **WEB-5** Reloading the page keeps the conversation. "New chat" starts over and keeps saved preferences. The server holds a limited number of chats, in memory only.
- **WEB-6** Product and shopper text is always inserted as text, never as HTML. The page loads nothing from other servers.
- **WEB-7** Turns are handled one at a time. If the LLM is not set up or a turn fails, the page says so in plain words, and the chat can go on.
