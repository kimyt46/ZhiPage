import { createPinia } from 'pinia'
import piniaPluginPersistedstate from 'pinia-plugin-persistedstate'

const pinia = createPinia()

// pinia-plugin-persistedstate v4：默认插件，具体 store 里用 persist 选项声明
pinia.use(piniaPluginPersistedstate)

export default pinia
