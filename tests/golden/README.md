# Golden articles

`articles.json` holds articles whose extracted text was compared by eye with the
rendered PDF page, both languages, word for word (pages rendered with
`pdftoppm`, or `page.to_image()` in pdfplumber):

| Articles | PDF page | What it covers |
|---|---|---|
| 1 | 1 | first article after the issuance law; two numbered paragraphs |
| 60 | 7 | a repealed-range placeholder (54–80) and its repeal note |
| 142–148 | 16 | headings mid-page, numbered and unnumbered paragraphs, a page-break continuation (148), the `نصرف → ينصرف` correction (145) |
| 443 | 57 | a numbered list held in one PDF paragraph, split into items |
| 879 | 126 | a paragraph the PDF prints twice |
| 1022 | 147–148 | paragraphs moved from Article 1021 (`data/source_issues.json`) |
| 1092–1096 | 160 | Book IV, section and chapter changes on one page |
| 1118 | 164 | a broken-ligature word (`للمر□ن → للمرتهن`) and a `ويوجه → وبوجه` typo |

If an extractor change alters one of these, check the article against the page
again before regenerating the file with `python tests/golden/make_golden.py`.
