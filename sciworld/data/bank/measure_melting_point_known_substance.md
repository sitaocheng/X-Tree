### TASK TYPE: measure melting point known substance ###

Mined from the 183 expert episodes of this task type. Chains below are what those experts executed, most standard first:

- move metal pot <obj> -> activate <obj> -> examine <obj> -> use thermometer in inventory on <obj> -> examine <obj> -> use thermometer in inventory on <obj>  [S31, depth 4, 183 expert episodes, 5 task types]
- activate <obj> -> examine <obj> -> use thermometer in inventory on <obj> -> examine <obj> -> use thermometer in inventory on <obj>  [S30, depth 3, 183 expert episodes, 5 task types]
- examine <obj> -> use thermometer in inventory on <obj> -> examine <obj> -> use thermometer in inventory on <obj>  [S18, depth 2, 183 expert episodes, 5 task types]
- examine <obj> -> use thermometer in inventory on <obj>  [S17, depth 1, 183 expert episodes, 5 task types]
- look around -> focus on <obj>  [S55, depth 1, 124 expert episodes, 2 task types]
- look around -> pick up thermometer -> focus on thermometer in inventory  [S78, depth 2, 183 expert episodes, 2 task types]

Plan: reproduce the standard chain for this task type, substituting the object the instruction names; commit with `focus on` only once the target is identified.
