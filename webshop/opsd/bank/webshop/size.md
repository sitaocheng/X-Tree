### TASK: goal requires a size option ###

The instruction names a size. Expert episodes that selected the goal's size on the product page before buying, and how they fared:

- search<query> -> click<item> -> click<option-flavor-name> -> click<option-size> -> click<buy>: 100% success (10 episodes, ABOVE base) -- search for the product; open a result item; select the goal's flavor name option; select the goal's size option; click Buy Now.
- search<query> -> click<item> -> click<option-size> -> click<option-flavor-name> -> click<buy>: 100% success (7 episodes, ABOVE base) -- search for the product; open a result item; select the goal's size option; select the goal's flavor name option; click Buy Now.
- search<query> -> click<item> -> click<option-size> -> click<option-color> -> click<buy>: 92% success (25 episodes, ABOVE base) -- search for the product; open a result item; select the goal's size option; select the goal's color option; click Buy Now.
- search<query> -> click<item> -> click<option> -> click<option-size> -> click<buy>: 58% success (53 episodes, ABOVE base) -- search for the product; open a result item; select an option the goal does NOT ask for (wasted step); select the goal's size option; click Buy Now.
- click<option-size> -> click<buy>: 57% success (278 episodes, at base) -- select the goal's size option; click Buy Now.
- search<query> -> click<item> -> click<option-size> -> click<option> -> click<buy>: 55% success (49 episodes, at base) -- search for the product; open a result item; select the goal's size option; select an option the goal does NOT ask for (wasted step); click Buy Now.

Plan: search with the product words plus the size value; open a matching item; click the exact size value the instruction asks for (it must be visible on the page); select any other required options the same way; then Buy Now.
