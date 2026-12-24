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
| src/genplanner/main/genplanner.py                       |      220 |       31 |       80 |       10 |     84% |194-\>196, 196-\>198, 269-270, 273-275, 298, 461, 588-611, 634, 650-651, 658, 661-\>664, 666 |
| src/genplanner/main/init\_validation.py                 |      179 |       11 |       74 |       11 |     91% |32, 64, 117, 155, 160, 204, 225-229, 244, 247-\>252, 302-\>308 |
| src/genplanner/norms.py                                 |       26 |        0 |       10 |        0 |    100% |           |
| src/genplanner/tasks/\_\_init\_\_.py                    |        4 |        0 |        0 |        0 |    100% |           |
| src/genplanner/tasks/feat2blocks.py                     |       75 |       49 |       30 |        6 |     30% |13-71, 80, 82, 84, 89-90, 93-95, 130-137 |
| src/genplanner/tasks/feat2func.py                       |        2 |        1 |        0 |        0 |     50% |         2 |
| src/genplanner/tasks/feat2parts.py                      |        2 |        1 |        0 |        0 |     50% |         2 |
| src/genplanner/tasks/feat2terr.py                       |      202 |      185 |       76 |        0 |      6% |23-34, 39-264, 268-348 |
| src/genplanner/tasks/outside\_roads.py                  |      138 |       12 |       62 |       13 |     86% |43, 81, 93, 105-106, 140, 142-\>136, 147, 150, 152, 165, 175-\>158, 191-\>204, 199-200 |
| src/genplanner/tasks/plan.py                            |      442 |       20 |      148 |       16 |     93% |143-\>156, 146, 204-206, 228-\>226, 264, 281, 319, 337-\>328, 365-374, 412-\>410, 420-\>404, 488, 513-\>511, 532, 535-\>534, 586 |
| src/genplanner/tasks/polygon\_splitter.py               |      306 |       39 |      124 |       37 |     81% |69, 87, 97, 103, 109, 114, 124-\>exit, 126, 133, 156, 167, 174, 190, 195, 199, 224-225, 231-232, 239, 262, 264, 277, 311-312, 317, 323, 325, 385, 403-\>408, 420-\>422, 445, 448-449, 462-\>465, 471, 518, 523-\>526, 542, 548, 553, 573, 577-578 |
| src/genplanner/utils/\_\_init\_\_.py                    |        1 |        0 |        0 |        0 |    100% |           |
| src/genplanner/utils/geom\_utils.py                     |      153 |       20 |       28 |        8 |     83% |16-18, 24, 36, 62, 97-105, 118, 123, 126, 149, 184-\>187, 195 |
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
| **TOTAL**                                               | **2170** |  **376** |  **758** |  **108** | **79%** |           |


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