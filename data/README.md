# Data

This folder is where the ESCO CSV files go. They are **not** included in this repository.

Put these four files here:

| File | Contents |
| --- | --- |
| `occupations_en.csv` | Occupations, ISCO groups, descriptions |
| `skills_en.csv` | Skills and competences, types, alternative labels |
| `occupationSkillRelations_en.csv` | Essential and optional skills for each occupation |
| `skillSkillRelations_en.csv` | Relations between skills |

## Where to get them

- Mirror used for development: <https://github.com/karam-hatem22/esco-dataset>
- Official source: the ESCO download page, <https://esco.ec.europa.eu/en/use-esco/download> (English CSV release)

Download the English CSV release, extract it, and copy the four files above into this folder. `python run.py` checks for them and stops with a clear message if any are missing.

The files are git-ignored on purpose: together they are tens of megabytes and they are not ours to redistribute.

## Attribution

This publication uses the ESCO classification of the European Commission.
