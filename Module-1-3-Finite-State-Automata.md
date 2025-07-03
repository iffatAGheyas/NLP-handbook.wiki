# Module 1.3: Finite-State Automata – Concept & Implementation

Finite-State Automata (FSA) are simple state-machines that accept or reject sequences of symbols. They’re the backbone of tokenizers, spell-checkers, lexical analyzers, and more.

![image](https://github.com/user-attachments/assets/259b6172-c28f-4ab5-8ded-c35935b04c22)

## 1. DIY DFA in Python

Here’s a minimal DFA implementation that recognizes binary strings ending in “01”:
```python
# dfa_demo.ipynb

# 1. Define the DFA components
states      = {'q0', 'q1', 'q2'}       # q0 = start, q2 = accepting
alphabet    = {'0', '1'}
start_state = 'q0'
accepting   = {'q2'}
transitions = {
    ('q0', '0'): 'q1',  ('q0', '1'): 'q0',
    ('q1', '0'): 'q1',  ('q1', '1'): 'q2',
    ('q2', '0'): 'q1',  ('q2', '1'): 'q0',
}

# 2. DFA class definition
class DFA:
    def __init__(self, states, alphabet, transitions, start, accepting):
        """
        :param states: set of states
        :param alphabet: set of symbols
        :param transitions: dict mapping (state, symbol) -> next_state
        :param start: start state
        :param accepting: set of accepting states
        """
        self.states = states
        self.alphabet = alphabet
        self.trans = transitions
        self.start = start
        self.accepting = accepting

    def accepts(self, s: str) -> bool:
        """
        Return True if the DFA accepts the input string s.
        """
        state = self.start
        for ch in s:
            # If there's no valid transition, reject
            if (state, ch) not in self.trans:
                return False
            state = self.trans[(state, ch)]
        # Accept if ending state is in the set of accepting states
        return state in self.accepting

# 3. Demo / Tests
if __name__ == "__main__":
    dfa = DFA(states, alphabet, transitions, start_state, accepting)
    tests = ['01', '101', '1101', '100', '010', '']  # include empty string test
    print("String → Accept?")
    print("-" * 20)
    for t in tests:
        result = dfa.accepts(t)
        print(f"{repr(t):>5} → {result}")
```

### **Output:**


![image](https://github.com/user-attachments/assets/05bdc02d-87e6-436a-9b7a-a462980b5e19)

## 2. Visualizing Your FSA

For presentations, draw your state-diagram (e.g. in draw.io or yEd):

![DFA for strings ending in “01”](images/module1_3_dfa_ending01.png)

Save the diagram as `images/module1_3_dfa_ending01.png` in your repo.
