import pygame
import torch
import torch.nn as nn
import torch.optim as optim
from Player import Ghost_Player

ghost = Ghost_Player(100, 420) 

class Hero_Player():
    def __init__(self, x, y):
        self.image = pygame.Surface((60, 80))
        self.image.fill((0, 0, 255))
        self.rect = self.image.get_rect(topleft=(x, y))
        self.speed = 5
        self.start_x = x
        self.start_y=y
        
        
        self.reset()
        
    def act(self, action):
        # 0 = idle, 1 = left, 2 = right, 3 = attack
        self.state = "idle"

        if action == 1:
            self.rect.x -= self.speed
        elif action == 2:
            self.rect.x += self.speed
        elif action == 3:
            self.state = "attack"

        self.rect.x = max(0, min(740, self.rect.x))

    def get_state(self, ghost):
        return torch.tensor([
            self.rect.x / 800,
            ghost.rect.x / 800,
            self.hp / 100,
            ghost.hp / 100,
            int(self.state == "attack"),
            abs(self.rect.x - ghost.rect.x) / 800
        ], dtype=torch.float32)

    def draw(self, screen):
        screen.blit(self.image, self.rect)

    
    def reset(self):
        self.rect.topleft = (self.start_x, self.start_y)
        self.hp = 100
        self.state = "idle"