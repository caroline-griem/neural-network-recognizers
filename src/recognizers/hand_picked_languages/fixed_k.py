#Not used for Fixed-K data generation
from recognizers.automata.automaton import State, Symbol
from recognizers.automata.finite_automaton import (
    FiniteAutomatonContainer,
    FiniteAutomatonTransition
)

def fixed_k_dfa(k: int) -> tuple[FiniteAutomatonContainer, None]:    
    num_states = k + 2
    q = list(map(State, range(num_states))) #list of states
    s0, s1 = map(Symbol, range(2))
    
    M = FiniteAutomatonContainer(
        num_states=num_states,
        alphabet_size=2,
        initial_state=q[0]
    )

    for i in range(k): 
        M.add_transition(FiniteAutomatonTransition(q[i], s0, q[i+1]))
        M.add_transition(FiniteAutomatonTransition(q[i], s1, q[i+1]))
    
    
    M.add_transition(FiniteAutomatonTransition(q[k], s1, q[k+1]))
    
    M.add_transition(FiniteAutomatonTransition(q[k+1], s1, q[k+1]))
    M.add_transition(FiniteAutomatonTransition(q[k+1], s0, q[k+1]))
    
    M.add_accept_state(q[k+1])
    return M, None
