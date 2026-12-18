### TASK TYPE: find non living thing ###

Mined from the 150 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to hallway -> go to hallway -> open door to workshop -> go to workshop -> look around  [S54, depth 4, 25 expert episodes, 6 task types]
- open door to hallway -> go to hallway -> open door to workshop -> go to workshop -> look around -> focus on <obj>  [S56, depth 5, 19 expert episodes, 3 task types]
- open door to hallway -> go to hallway -> open door to <obj>  [S2, depth 2, 97 expert episodes, 22 task types]
- open door to hallway -> go to hallway  [S1, depth 1, 97 expert episodes, 22 task types]
- open door to kitchen -> go to kitchen  [S10, depth 1, 74 expert episodes, 21 task types]
- open door to hallway -> go to hallway -> open door to bedroom -> go to bedroom -> look around  [S29, depth 4, 23 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
