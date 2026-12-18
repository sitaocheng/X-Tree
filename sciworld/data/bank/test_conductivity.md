### TASK TYPE: test conductivity ###

Mined from the 450 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- wait1 -> look around -> move <obj> box -> wait1  [S15, depth 3, 448 expert episodes]
- look around -> move <obj> box -> wait1  [S14, depth 2, 448 expert episodes]
- move <obj> box -> wait1  [S11, depth 1, 448 expert episodes, 2 task types]
- connect <obj> -> connect <obj>  [S0, depth 1, 450 expert episodes, 4 task types]
- wait1 -> wait1  [S69, depth 1, 450 expert episodes, 6 task types]
- open door to hallway -> go to hallway -> open door to workshop -> go to workshop  [S7, depth 3, 434 expert episodes, 11 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
