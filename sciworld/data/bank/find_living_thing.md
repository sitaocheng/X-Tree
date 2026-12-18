### TASK TYPE: find living thing ###

Mined from the 150 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to outside -> go to outside -> look around  [S25, depth 2, 136 expert episodes, 4 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj>  [S27, depth 4, 119 expert episodes, 2 task types]
- open door to outside -> go to outside -> look around -> focus on <obj>  [S26, depth 3, 119 expert episodes, 3 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj> -> open door to kitchen -> go to kitchen  [S28, depth 5, 71 expert episodes, 2 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj> -> open door to green house -> go to green house  [S41, depth 6, 48 expert episodes, 2 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj> -> open door to green house  [S40, depth 5, 48 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
