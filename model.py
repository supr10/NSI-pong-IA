import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pong import *
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
class Simulation(gym.Env):
    def __init__(self):
        super(Simulation, self).__init__()
        self.action_space = spaces.Discrete(3)      # 0: None, 1: Up, 2: Down
        #5 neurones "d'entrée"
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):       #met la sim à 0
        global position_pong1, position_balle, position_pong2, direction_balle
        super().reset(seed=seed, options=options)
        
        position_balle = [320, 240]
        direction_balle = (5, 0.5)
        self.pdy = 240
        position_pong1 = self.pdy

        norm_bx = (position_balle[0] / 320.0) - 1.0
        norm_by = (position_balle[1] / 240.0) - 1.0
        norm_pdy = (position_pong1 / 240.0) - 1.0
        
        observation = np.array([norm_bx, norm_by, norm_pdy, direction_balle[0] / 10.0, direction_balle[1] / 10.0], dtype=np.float32)
        return observation, {}

    def step(self, action):
        global position_pong1, position_balle, position_pong2, direction_balle
        reward = 0
        if action == 1:
            self.pdy += 5
        elif action == 2:
            self.pdy -= 5
            
        self.pdy = max(0, min(hauteur_fenetre, self.pdy))
        position_pong1 = self.pdy

        if self.pdy <= 0 or self.pdy >= hauteur_fenetre:
            reward -= 0.05

        direction_balle = detection_impact_pong(position_pong1, position_pong2, position_balle, direction_balle)
        direction_balle = detection_bord(position_balle, direction_balle)
        sortie = detection_sortie(position_balle)
        position_balle = deplacement_balle(position_balle, direction_balle)

        dist = (position_pong2 - position_balle[1])**2

        if sortie == "pong1":
            reward -= 1.0  
        elif sortie == "pong2":
            reward += 1.0   

        reward += int(toucheraquetteia(position_pong1, position_balle, direction_balle))*10
        terminated = (sortie != "continue")
        truncated = False

        norm_bx = (position_balle[0] / 320.0) - 1.0
        norm_by = (position_balle[1] / 240.0) - 1.0
        norm_pdy = (position_pong1 / 240.0) - 1.0

        observation = np.array([norm_bx, norm_by, norm_pdy, direction_balle[0] / 10.0, direction_balle[1] / 10.0], dtype=np.float32)
        return observation, reward, terminated, truncated, {}
    
    def render(self):
        afficher_pour_ia()



if __name__ == "__main__":
    env = Simulation()
    machine = PPO("MlpPolicy", env, verbose=1)
    machine.learn(total_timesteps=10000) 
    machine.save("pong_ai_super_style")
