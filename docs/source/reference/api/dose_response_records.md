---
myst:
  html_meta:
    description: Write each cell type's dose-response record, in the shape of OECD's reporting module for benchmark-dose analyses of omics data, with the tables behind it, a statement on R-ODAF's rules, a methods paragraph and a manifest of every file.
---

# Dose-response records

Write the record of each cell type that a dose-response run checked, with the tables behind it, a methods paragraph and a manifest; [Dose-response record files](../reference/dose-response-records/) specifies the files and the keys, and [Record each cell type's analysis](../statistics/potency/#dose-response-records) shows how to use them. The methods `record()` and `methods_text()` of a dose-response result give one cell type's record and the methods paragraph.

```{eval-rst}
.. automodule:: cytepool.io.dose_response_record_files
   :no-members:
   :no-index:

.. autofunction:: cytepool.write_dose_response_records
```
