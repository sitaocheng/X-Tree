### TASK TYPE: test conductivity of unknown substances ###

Mined from the 300 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to hallway -> go to hallway -> open door to workshop -> go to workshop -> pick up <obj> -> focus on <obj> -> drop <obj>  [S24, depth 5, 274 expert episodes, 2 task types]
- open door to hallway -> go to hallway -> open door to workshop -> go to workshop -> pick up <obj> -> focus on <obj>  [S23, depth 4, 274 expert episodes, 2 task types]
- pick up <obj> -> focus on <obj>  [S22, depth 1, 300 expert episodes, 3 task types]
- connect <obj> -> connect <obj>  [S0, depth 1, 300 expert episodes, 4 task types]
- wait1 -> wait1  [S69, depth 1, 300 expert episodes, 6 task types]
- connect <obj> wire terminal 1 -> connect <obj> wire terminal 1 -> connect <obj> -> connect <obj>  [S3, depth 2, 248 expert episodes, 4 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
