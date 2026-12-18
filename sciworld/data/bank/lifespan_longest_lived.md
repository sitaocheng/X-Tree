### TASK TYPE: lifespan longest lived ###

Mined from the 62 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to outside -> go to outside -> focus on <obj> -> wait1  [S47, depth 3, 56 expert episodes, 2 task types]
- open door to outside -> go to outside -> focus on <obj>  [S42, depth 2, 56 expert episodes, 3 task types]
- open door to kitchen -> go to kitchen -> open door to outside -> go to outside -> focus on <obj> -> wait1  [S63, depth 4, 24 expert episodes, 2 task types]
- focus on <obj> -> wait1  [S68, depth 1, 36 expert episodes, 3 task types]
- open door to hallway -> go to hallway -> open door to kitchen -> go to kitchen -> open door to outside -> go to outside -> focus on <obj> -> wait1  [S58, depth 4, 12 expert episodes, 2 task types]
- open door to hallway -> go to hallway -> open door to green house -> go to green house -> open door to outside -> go to outside -> focus on <obj> -> wait1  [S71, depth 4, 9 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
