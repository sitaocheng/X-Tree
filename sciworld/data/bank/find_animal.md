### TASK TYPE: find animal ###

Mined from the 150 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to outside -> go to outside -> look around  [S25, depth 2, 136 expert episodes, 4 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj>  [S27, depth 4, 122 expert episodes, 2 task types]
- open door to outside -> go to outside -> look around -> focus on <obj>  [S26, depth 3, 122 expert episodes, 3 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj> -> open door to kitchen -> go to kitchen  [S28, depth 5, 89 expert episodes, 2 task types]
- open door to outside -> go to outside  [S12, depth 1, 136 expert episodes, 21 task types]
- open door to outside -> go to outside -> look around -> focus on <obj> -> pick up <obj> -> open door to kitchen -> go to kitchen -> move <obj> box  [S46, depth 6, 28 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
