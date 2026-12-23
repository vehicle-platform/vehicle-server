# Knowledge routing question set (T84)

48 questions per locale (`en`, `tr`; the Turkish file is test data for the i18n layer, D-125) for
one decision of the deterministic router: does a question go to the cited library
(`search_knowledge`) or to a tool about the rider's own bike? Half are general questions that name
a symptom or a signal ("What happens if the chain is adjusted too tight?"), half are the opposite
case ("My chain is making noise, what is it?").

The set was written before the rule (`general` and `own_bike` in `chat/locales/*.json`). `tune`
items were used to write it; `check` items were counted only.

| Locale | Split | General: before | General: after | Own bike: before | Own bike: after |
|---|---|---:|---:|---:|---:|
| en | tune | 0/12 | 10/12 | 12/12 | 12/12 |
| en | check | 0/12 | 11/12 | 12/12 | 12/12 |
| tr | tune | 1/12 | 7/12 | 11/12 | 11/12 |
| tr | check | 0/12 | 9/12 | 12/12 | 12/12 |

Limits: the author also wrote the router, so this is an optimistic bound. A bare "What is X?" /
"X nedir?" stays with the live tools, because the words do not tell "battery sulfation" from
"battery voltage". Do not tune on the `check` items.
