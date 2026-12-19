
package com.rebuild.backend.config;

import com.rebuild.backend.entity.Role;
import com.rebuild.backend.enums.RoleName;
import com.rebuild.backend.repository.RoleRepository;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

import org.springframework.boot.CommandLineRunner;
import org.springframework.stereotype.Component;

@Component
@RequiredArgsConstructor
@Slf4j
public class DataInitializer implements CommandLineRunner {

    private final RoleRepository roleRepository;

    @Override
    public void run(String... args) {

        for (RoleName roleName : RoleName.values()) {

            if (!roleRepository.existsByName(roleName)) {

                Role role = new Role();
                role.setName(roleName);

                roleRepository.save(role);

                log.info("Created default role: {}", roleName);
            }
        }

        log.info("Default role initialization completed.");
    }
}
