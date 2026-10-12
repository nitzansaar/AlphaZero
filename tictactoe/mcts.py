import numpy as np
import math
from config import Config as cfg

class Node:
    __slots__ = ('_state', 'player', 'total_visits_N', 'total_action_value_of_next_state_W',
                 'mean_action_value_of_next_state_Q', 'prior_probs_P', 'children', 'parent', 'action_index')

    def __init__(self, prior_prob, player, parent=None, action_index=None): # create a new node for the action
        self._state = None
        self.player = player
        self.total_visits_N = 0 # total visits to the node
        self.total_action_value_of_next_state_W = 0 # total action value of the next state
        self.mean_action_value_of_next_state_Q = 0 # mean action value of the next state
        self.prior_probs_P = prior_prob # prior probability of the action
        self.children = {} # children of the node
        self.parent = parent # parent of the node
        self.action_index = action_index

    @property
    def state(self):
        # Built on first use: most children are never visited, so copying the
        # board for each of them up front is wasted work.
        if self._state is None and self.action_index is not None:
            state = self.parent.state * -1
            state[self.action_index] = -1
            self._state = state
        return self._state

    @state.setter
    def state(self, state):
        self._state = state

    def set_state(self,state):
        self._state = state

    def expand(self,action_probs,player,parent):
        for i in np.flatnonzero(action_probs):
            i = int(i)
            self.children[i] = Node(float(action_probs[i]), player, parent, i) # create a new node for the action

    def is_leaf_node(self):
        return len(self.children) == 0 # check if the node is a leaf node

    def select_best_child(self):
        best_uscore = float('-inf')
        Cs = cfg.MCTS_UCB_C  # Use configurable exploration constant (sqrt(2) like AlphaGo Zero)
        sqrt_Ns = math.sqrt(self.total_visits_N)
        for i, child in self.children.items():
            # same expression and evaluation order as before, so scores (and ties) are identical
            Uscore = child.mean_action_value_of_next_state_Q + Cs * child.prior_probs_P * sqrt_Ns / (1 + child.total_visits_N)
            if best_uscore < Uscore: # update the best child if the new child has a higher Uscore
                best_uscore = Uscore
                best_child_index = i
        return best_child_index,self.children[best_child_index]
class MonteCarloTreeSearch:
    def __init__(self,game,policy_value_network):
        self.game = game
        self.policy_value_network = policy_value_network
        
    def init_root_node(self):
        root_state = np.zeros(cfg.ACTION_SIZE) 
        root_node = Node(prior_prob = 0, player = 1, action_index = None) # create a new node for the root node
        root_node.set_state(root_state)
        return root_node

    def backup(self, mtc_steps, winner, player, value):
        # Each node's Q is from the perspective of the player who moved into it
        # (its parent's player), i.e. the opposite of node.player.
        leaf_player = mtc_steps[-1].player
        for node in reversed(mtc_steps):
            node.total_visits_N += 1
            if winner == None:
                # nn value is from the leaf's side-to-move perspective
                node_value = -value if node.player == leaf_player else value
            elif winner == 0:
                node_value = 0
            else:
                node_value = -1 if winner == node.player else 1
            node.total_action_value_of_next_state_W = node.total_action_value_of_next_state_W + node_value
            node.mean_action_value_of_next_state_Q = node.total_action_value_of_next_state_W / node.total_visits_N # update the mean action value of the next state

    def run_simulation(self, root_node, num_simulations=1600, player=1): # run the simulation for the given number of simulations
        root_state = root_node.state
        next_player = -1 * player # switch player
        value, action_probs = self.policy_value_network(root_state, player) #call the nn with player info
        valid_moves = self.game.get_valid_moves(root_state)
        action_probs = action_probs * valid_moves
        root_node.expand(action_probs=action_probs, player=next_player, parent=root_node) 
        for _ in range(num_simulations):
            backup_steps = [root_node]
            node = root_node
            while node.is_leaf_node() == False: # keep traversing until we reach a leaf node
                action_index, node = node.select_best_child() #UCB score to select the best child
                backup_steps.append(node) # add the node to the backup steps
            leaf_node = node 
            leaf_node_state = leaf_node.state # next state from the next player's perspective

            # Only lines through the stone just played can have made five in a row
            if self.game.five_through(leaf_node_state, action_index):
                winner = -1 * leaf_node.player # the player who just moved won
            elif not (leaf_node_state == 0).any():
                winner = 0 # draw: board full
            else:
                winner = None

            value = None
            if winner == None:
                # the network is only needed for positions that aren't already decided
                value,action_probs = self.policy_value_network(leaf_node_state, leaf_node.player) # pass player for canonical representation
                valid_moves = self.game.get_valid_moves(leaf_node_state)
                action_probs = action_probs * valid_moves
                next_player = leaf_node.player * -1 # switch player
                leaf_node.expand(action_probs=action_probs, player=next_player, parent=leaf_node)
            
            self.backup(backup_steps, winner, player, value) # backup the value to the root node
        return root_node

    def select_move(self,node,mode="exploit",temperature=1):
        visits = [(k, v.total_visits_N) for k, v in node.children.items()] # list of tuples (action_index, total_visits)
        # exploit: select the action with the most visits
        # explore: select the action with the probability of the visits
        if mode=="exploit":
            # most visits; ties (common when the search is spread thin) go to the higher prior
            action_index = max(visits, key=lambda t: (t[1], node.children[t[0]].prior_probs_P))[0]
        elif mode=="explore":
            visit_options = [k for k, v in node.children.items()] # list of action indices
            probs = [v.total_visits_N ** (1 / temperature) for k, v in node.children.items()] # list of probabilities
            probs = [t / sum(probs) for t in probs] # normalize the probabilities
            action_index = np.random.choice(visit_options,1,p=probs)[0]
        action = np.zeros(cfg.ACTION_SIZE)
        action[action_index] = 1
        subtree = node.children[action_index]
        action_probs = np.zeros(cfg.ACTION_SIZE)
        for k, v in node.children.items():
            action_probs[k] = v.total_visits_N
        # Normalize probabilities (ensure they sum to 1)
        total_visits = np.sum(action_probs)
        if total_visits > 0:
            action_probs = action_probs / total_visits
        else:
            # Fallback: uniform distribution if no visits
            action_probs = action_probs / len(node.children) if len(node.children) > 0 else action_probs
        return action, subtree, action_probs
        
            
