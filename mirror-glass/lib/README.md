# lib/

## JSZip

Download `jszip.min.js` from https://stuk.github.io/jszip/ and place it here.

Without it, DOM capture sessions export as JSON only (no ZIP with screenshots).
Tab capture sessions export as .webm regardless.

```bash
curl -o jszip.min.js https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js
```
