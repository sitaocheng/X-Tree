### TASK TYPE: find plant ###

Mined from the 150 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- look around -> focus on <obj>  [S50, depth 1, 146 expert episodes, 2 task types]
- open door to green house -> go to green house  [S51, depth 1, 135 expert episodes, 14 task types]
- open door to hallway -> go to hallway -> open door to green house -> go to green house  [S35, depth 3, 72 expert episodes, 10 task types]
- open door to outside -> go to outside -> open door to kitchen -> go to kitchen -> open door to bathroom  [S72, depth 3, 16 expert episodes, 2 task types]
- open door to hallway -> go to hallway -> open door to <obj>  [S2, depth 2, 132 expert episodes, 22 task types]
- open door to hallway -> go to hallway  [S1, depth 1, 132 expert episodes, 22 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
