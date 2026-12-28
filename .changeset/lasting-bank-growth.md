---
"@magnitudedev/cli": patch
---

Keep the memory the next request takes back out of a mixture-of-experts model's expert bank, so requests stop taking an expert slot from the bank and giving it back every time.
