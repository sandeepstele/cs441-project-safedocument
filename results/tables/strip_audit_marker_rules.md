**Marker-stripping rules: a prose-length removal would be a defect (prose threshold 12 words)**

| rule                    | kind            | distinct_strings   | total_removals   | documents_touched   | max_words   | median_words   | prose_candidates   |
|:------------------------|:----------------|:-------------------|:-----------------|:--------------------|:------------|:---------------|:-------------------|
| email_header_block      | email_header    | 250                | 273              | 5                   | 25          | 15.000         | 211                |
| inline_header_residue   | email_header    | 149                | 149              | 1                   | 28          | 20.000         | 140                |
| quoted_header_block     | reply_chain     | 154                | 155              | 2                   | 32          | 20.000         | 137                |
| on_wrote                | reply_chain     | 131                | 131              | 1                   | 34          | 28.000         | 130                |
| forwarded_message_rule  | reply_chain     | 24                 | 24               | 1                   | 28          | 21.500         | 23                 |
| sig_signoff_block       | signature       | 52                 | 58               | 3                   | 28          | 3.500          | 16                 |
| lotus_notes_banner      | reply_chain     | 9                  | 9                | 1                   | 28          | 23.000         | 9                  |
| original_message_rule   | reply_chain     | 9                  | 9                | 1                   | 26          | 25.000         | 9                  |
| notes_sender_banner     | reply_chain     | 6                  | 6                | 1                   | 29          | 24.500         | 5                  |
| disclaimer_this_message | disclaimer      | 5                  | 5                | 1                   | 28          | 26.000         | 5                  |
| begin_forwarded_message | reply_chain     | 5                  | 5                | 1                   | 21          | 20.000         | 5                  |
| sig_mobile_footer       | signature       | 8                  | 18               | 8                   | 29          | 9.000          | 3                  |
| sig_contact_block       | signature       | 76                 | 114              | 20                  | 14          | 2.000          | 2                  |
| sig_rfc_delimiter       | signature       | 2                  | 2                | 1                   | 27          | 26.000         | 2                  |
| outlook_separator       | reply_chain     | 2                  | 2                | 1                   | 16          | 13.000         | 1                  |
| redaction_token_title   | redaction_hole  | 1                  | 1431             | 258                 | 1           | 1.000          | 0                  |
| redaction_token         | redaction_hole  | 1                  | 3                | 3                   | 1           | 1.000          | 0                  |
| redaction_public_filing | redaction       | 1                  | 1060             | 139                 | 4           | 4.000          | 0                  |
| redaction_email         | redaction_hole  | 33                 | 209              | 29                  | 1           | 1.000          | 0                  |
| redaction_bracketed     | redaction_hole  | 32                 | 92               | 11                  | 7           | 2.000          | 0                  |
| bates                   | bates           | 2986               | 3143             | 4                   | 4           | 1.000          | 0                  |
| page_number_bare_line   | page_number     | 713                | 10762            | 102                 | 7           | 1.000          | 0                  |
| page_number             | page_number     | 639                | 639              | 1                   | 4           | 4.000          | 0                  |
| page_id                 | page_id         | 1246               | 1326             | 2                   | 1           | 1.000          | 0                  |
| inline_stamp_prefix     | stamp_line      | 9                  | 95               | 11                  | 6           | 3.000          | 0                  |
| exhibit_sticker_party   | exhibit_sticker | 12                 | 12               | 1                   | 3           | 3.000          | 0                  |
| exhibit_sticker_ex_no   | exhibit_sticker | 189                | 189              | 1                   | 3           | 3.000          | 0                  |
| dot_leader              | redaction       | 86                 | 1559             | 69                  | 1           | 1.000          | 0                  |
| document_placeholder    | placeholder     | 1                  | 1                | 1                   | 2           | 2.000          | 0                  |
| case_number             | case_number     | 26                 | 737              | 131                 | 1           | 1.000          | 0                  |
| stamp_line              | stamp_line      | 35                 | 2381             | 119                 | 7           | 3.000          | 0                  |
