### TASK: goal requires a color option ###

The instruction names a color. Expert episodes that selected the goal's color on the product page before buying, and how they fared:

- search<query> -> click<item> -> click<option-size> -> click<option-color> -> click<buy>: 92% success (25 episodes, ABOVE base) -- search for the product; open a result item; select the goal's size option; select the goal's color option; click Buy Now.
- search<query> -> click<item> -> click<option> -> click<option-color> -> click<buy>: 90% success (10 episodes, ABOVE base) -- search for the product; open a result item; select an option the goal does NOT ask for (wasted step); select the goal's color option; click Buy Now.
- click<option-color> -> click<buy>: 84% success (139 episodes, ABOVE base) -- select the goal's color option; click Buy Now.
- search<query> -> click<item> -> click<option-color> -> click<buy>: 81% success (94 episodes, ABOVE base) -- search for the product; open a result item; select the goal's color option; click Buy Now.
- click<option-color> -> click<option> -> click<buy>: 62% success (34 episodes, ABOVE base) -- select the goal's color option; select an option the goal does NOT ask for (wasted step); click Buy Now.
- search<query> -> click<item> -> click<option-color> -> click<option> -> click<buy>: 56% success (27 episodes, at base) -- search for the product; open a result item; select the goal's color option; select an option the goal does NOT ask for (wasted step); click Buy Now.

Plan: search with the product words plus the color value; open a matching item; click the exact color value the instruction asks for (it must be visible on the page); select any other required options the same way; then Buy Now.
