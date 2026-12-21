---
"@magnitudedev/cli": patch
---

Let Gemma 4 answer a `response_format` JSON schema without a Markdown code fence. The fence was mandatory, which lowered the accuracy of short answers such as a number from a list.
