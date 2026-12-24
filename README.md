# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/DDonnyy/GenPlanner-lib/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                    |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|-------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/genplanner/\_\_init\_\_.py                          |        7 |        0 |        0 |        0 |    100% |           |
| src/genplanner/\_config.py                              |       40 |        0 |        6 |        2 |     96% |38-\>exit, 60-\>exit |
| src/genplanner/\_version.py                             |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/errors/\_\_init\_\_.py                   |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/errors/errors.py                         |       19 |        0 |        2 |        0 |    100% |           |
| src/genplanner/main/\_\_init\_\_.py                     |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/main/genplanner.py                       |      158 |        5 |       62 |        6 |     95% |209-\>211, 211-\>213, 309-311, 334, 347-\>350, 502 |
| src/genplanner/main/init\_validation.py                 |      179 |       11 |       74 |       11 |     91% |32, 64, 117, 155, 160, 204, 225-229, 244, 247-\>252, 302-\>308 |
| src/genplanner/norms.py                                 |       40 |        0 |       18 |        0 |    100% |           |
| src/genplanner/tasks/\_\_init\_\_.py                    |        0 |        0 |        0 |        0 |    100% |           |
| src/genplanner/tasks/outside\_roads.py                  |      158 |       14 |       70 |       16 |     86% |43, 81, 93, 105-106, 143, 146, 156, 158-\>152, 163, 166, 168, 181, 191-\>174, 193-\>174, 218-\>231, 226-227 |
| src/genplanner/tasks/plan.py                            |      431 |       33 |      140 |       14 |     90% |148-\>162, 151, 213-215, 225, 230-231, 237-\>235, 259-268, 301-317, 382, 412-\>410, 431, 434-\>433, 492, 532 |
| src/genplanner/tasks/polygon\_splitter.py               |      323 |       37 |      128 |       36 |     83% |69, 87, 97, 103, 109, 114, 124-\>exit, 126, 133, 156, 167, 174, 190, 195, 199, 224-225, 231-232, 239, 262, 264, 277, 311-312, 317, 323, 325, 364-\>368, 403, 421-\>426, 438-\>440, 463, 466-467, 485-\>488, 542, 547-\>550, 572, 577, 597, 601-602 |
| src/genplanner/tasks/steep\_streets.py                  |       96 |        7 |       28 |        3 |     90% |49, 106-109, 122-123 |
| src/genplanner/tasks/street\_net.py                     |      511 |       11 |      204 |       14 |     97% |81-82, 98, 230-\>232, 232-\>234, 235, 246-\>238, 251, 261, 335, 371, 415-\>427, 448-\>452, 515, 675, 682 |
| src/genplanner/tasks/terrain.py                         |      247 |       13 |       62 |       13 |     92% |42, 47, 55, 82, 101, 103, 107, 119-120, 190, 193, 255-\>258, 263, 324 |
| src/genplanner/utils/\_\_init\_\_.py                    |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/utils/geom\_utils.py                     |      131 |        4 |       24 |        4 |     95% |34, 86, 119, 165 |
| src/genplanner/zone\_relations/\_\_init\_\_.py          |        2 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zone\_relations/forbidden\_terr\_kind.py |        2 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zone\_relations/relation\_matrix.py      |      202 |        2 |       92 |        4 |     98% |121-\>125, 175, 358, 376-\>378 |
| src/genplanner/zones/\_\_init\_\_.py                    |        7 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zones/\_basic\_func\_zones.py            |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zones/\_basic\_terr\_zones.py            |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zones/abc\_zone.py                       |       23 |        4 |        4 |        0 |     78% | 35, 88-90 |
| src/genplanner/zones/basic\_zone.py                     |        9 |        0 |        2 |        0 |    100% |           |
| src/genplanner/zones/functional\_zones.py               |       50 |        1 |       14 |        1 |     97% |        23 |
| src/genplanner/zones/genplan\_zone.py                   |       14 |        0 |        0 |        0 |    100% |           |
| src/genplanner/zones/territory\_zones.py                |       40 |        0 |        6 |        0 |    100% |           |
| **TOTAL**                                               | **2695** |  **142** |  **936** |  **124** | **92%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/DDonnyy/GenPlanner-lib/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/DDonnyy/GenPlanner-lib/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/DDonnyy/GenPlanner-lib/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/DDonnyy/GenPlanner-lib/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FDDonnyy%2FGenPlanner-lib%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/DDonnyy/GenPlanner-lib/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.