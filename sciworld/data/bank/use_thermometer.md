### TASK TYPE: use thermometer ###

Mined from the 270 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- open door to hallway -> go to hallway -> open door to living room -> go to living room -> look around  [S16, depth 4, 200 expert episodes, 2 task types]
- look around -> pick up thermometer -> focus on thermometer in inventory  [S78, depth 2, 270 expert episodes, 2 task types]
- look around -> pick up thermometer  [S77, depth 1, 270 expert episodes, 6 task types]
- open door to kitchen -> go to kitchen -> look around -> pick up thermometer -> focus on thermometer in inventory  [S34, depth 4, 242 expert episodes, 2 task types]
- open door to kitchen -> go to kitchen -> look around -> pick up thermometer  [S33, depth 3, 242 expert episodes, 6 task types]
- open door to hallway -> go to hallway -> open door to bedroom -> go to bedroom -> look around  [S29, depth 4, 142 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
