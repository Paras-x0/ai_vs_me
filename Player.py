import pygame


class Ghost_Player():
    def __init__(self, x, y):
        self.image = pygame.Surface((60, 80))
        self.image.fill((255, 0, 0))
        self.rect = self.image.get_rect(topleft=(x, y))
        self.speed = 5
        self.start_x = x
        self.start_y = y
        self.reset()

    def handle_input(self):
        keys = pygame.key.get_pressed()
        self.state = "idle"

        if keys[pygame.K_a]:
            self.rect.x -= self.speed
        if keys[pygame.K_d]:
            self.rect.x += self.speed
        if keys[pygame.K_SPACE]:
            self.state = "attack"

        self.rect.x = max(0, min(740, self.rect.x))

    def update(self):
        self.handle_input()

    def draw(self, screen):
        screen.blit(self.image, self.rect)

    
    def reset(self):
        self.rect.topleft = (self.start_x, self.start_y)
        self.hp = 100
        self.state = "idle"