#!/bin/bash
# Setup Redis for ShallowSeek LMCache
# ====================================
#
# This script installs and configures Redis for use with ShallowSeek's
# LMCache system (used by SLM layers for context retention).
#
# Usage:
#   ./scripts/setup_redis.sh [OPTIONS]
#
# Options:
#   --install         Install Redis (requires sudo)
#   --configure       Configure Redis for ShallowSeek
#   --start           Start Redis service
#   --test            Test Redis connection
#   --all             Do everything (install, configure, start, test)
#   --port PORT       Redis port (default: 6379)
#   --max-memory MB   Max memory in MB (default: 2048)
#   --persistence     Enable persistence (default: off for cache)
#   --help            Show this help

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default configuration
REDIS_PORT=6379
REDIS_MAX_MEMORY=2048  # MB
REDIS_CONFIG_FILE="/etc/redis/redis.conf"
REDIS_CUSTOM_CONFIG="$HOME/.shallowseek/redis.conf"
ENABLE_PERSISTENCE=false

# Functions
print_header() {
    echo -e "${BLUE}=================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}=================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# Check if Redis is installed
check_redis_installed() {
    if command -v redis-server &> /dev/null; then
        return 0
    else
        return 1
    fi
}

# Install Redis
install_redis() {
    print_header "Installing Redis"

    if check_redis_installed; then
        print_warning "Redis is already installed"
        redis-server --version
        return 0
    fi

    # Detect OS
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt-get &> /dev/null; then
            # Debian/Ubuntu
            print_info "Detected Debian/Ubuntu, using apt-get..."
            sudo apt-get update
            sudo apt-get install -y redis-server
        elif command -v yum &> /dev/null; then
            # CentOS/RHEL
            print_info "Detected CentOS/RHEL, using yum..."
            sudo yum install -y redis
        elif command -v dnf &> /dev/null; then
            # Fedora
            print_info "Detected Fedora, using dnf..."
            sudo dnf install -y redis
        else
            print_error "Unsupported Linux distribution"
            exit 1
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        print_info "Detected macOS, using Homebrew..."
        if ! command -v brew &> /dev/null; then
            print_error "Homebrew not found. Please install from https://brew.sh"
            exit 1
        fi
        brew install redis
    else
        print_error "Unsupported operating system: $OSTYPE"
        exit 1
    fi

    print_success "Redis installed successfully"
    redis-server --version
}

# Configure Redis for ShallowSeek
configure_redis() {
    print_header "Configuring Redis for ShallowSeek"

    # Create config directory
    mkdir -p "$HOME/.shallowseek"

    # Create custom Redis configuration
    cat > "$REDIS_CUSTOM_CONFIG" <<EOF
# ShallowSeek Redis Configuration
# Generated on $(date)

# Network
port $REDIS_PORT
bind 127.0.0.1

# Memory Management
maxmemory ${REDIS_MAX_MEMORY}mb
maxmemory-policy allkeys-lru  # Evict least recently used keys

# Persistence (disabled for cache-only mode)
EOF

    if [ "$ENABLE_PERSISTENCE" = true ]; then
        cat >> "$REDIS_CUSTOM_CONFIG" <<EOF
save 900 1      # Save after 900 sec if at least 1 key changed
save 300 10     # Save after 300 sec if at least 10 keys changed
save 60 10000   # Save after 60 sec if at least 10000 keys changed
appendonly yes  # Enable AOF persistence
EOF
    else
        cat >> "$REDIS_CUSTOM_CONFIG" <<EOF
save ""         # Disable RDB snapshots
appendonly no   # Disable AOF persistence
EOF
    fi

    cat >> "$REDIS_CUSTOM_CONFIG" <<EOF

# Performance
tcp-backlog 511
timeout 0
tcp-keepalive 300

# Logging
loglevel notice
logfile "$HOME/.shallowseek/redis.log"

# ShallowSeek specific
# Database 0: Conversation memory (SLM)
# Database 1: Tool execution cache
# Database 2: Long-term memory
databases 16

# Security (local only)
protected-mode yes
EOF

    print_success "Configuration written to $REDIS_CUSTOM_CONFIG"
    print_info "Memory limit: ${REDIS_MAX_MEMORY}MB"
    print_info "Persistence: $ENABLE_PERSISTENCE"
    print_info "Port: $REDIS_PORT"
}

# Start Redis
start_redis() {
    print_header "Starting Redis"

    # Check if already running
    if pgrep -x redis-server > /dev/null; then
        print_warning "Redis is already running"
        return 0
    fi

    # Start Redis with custom config
    if [ -f "$REDIS_CUSTOM_CONFIG" ]; then
        print_info "Starting with custom config: $REDIS_CUSTOM_CONFIG"
        redis-server "$REDIS_CUSTOM_CONFIG" --daemonize yes
    else
        print_warning "Custom config not found, starting with defaults"
        redis-server --daemonize yes --port $REDIS_PORT
    fi

    # Wait for Redis to start
    sleep 2

    if pgrep -x redis-server > /dev/null; then
        print_success "Redis started successfully"
    else
        print_error "Failed to start Redis"
        exit 1
    fi
}

# Stop Redis
stop_redis() {
    print_header "Stopping Redis"

    if ! pgrep -x redis-server > /dev/null; then
        print_warning "Redis is not running"
        return 0
    fi

    redis-cli -p $REDIS_PORT shutdown
    sleep 1

    if ! pgrep -x redis-server > /dev/null; then
        print_success "Redis stopped successfully"
    else
        print_error "Failed to stop Redis"
        exit 1
    fi
}

# Test Redis connection
test_redis() {
    print_header "Testing Redis Connection"

    # Check if Redis is running
    if ! pgrep -x redis-server > /dev/null; then
        print_error "Redis is not running"
        return 1
    fi

    # Test connection
    print_info "Testing PING command..."
    if redis-cli -p $REDIS_PORT ping | grep -q PONG; then
        print_success "PING successful"
    else
        print_error "PING failed"
        return 1
    fi

    # Test SET/GET
    print_info "Testing SET/GET commands..."
    redis-cli -p $REDIS_PORT SET shallowseek:test "Hello ShallowSeek" > /dev/null
    VALUE=$(redis-cli -p $REDIS_PORT GET shallowseek:test)
    if [ "$VALUE" = "Hello ShallowSeek" ]; then
        print_success "SET/GET successful"
    else
        print_error "SET/GET failed"
        return 1
    fi

    # Clean up test key
    redis-cli -p $REDIS_PORT DEL shallowseek:test > /dev/null

    # Show info
    print_info "Redis Info:"
    redis-cli -p $REDIS_PORT INFO server | grep redis_version
    redis-cli -p $REDIS_PORT INFO memory | grep used_memory_human
    redis-cli -p $REDIS_PORT INFO stats | grep total_commands_processed

    print_success "All tests passed!"
}

# Show Redis status
show_status() {
    print_header "Redis Status"

    if pgrep -x redis-server > /dev/null; then
        print_success "Redis is running"

        # Get process info
        PID=$(pgrep -x redis-server)
        print_info "PID: $PID"

        # Get memory usage
        MEM=$(redis-cli -p $REDIS_PORT INFO memory | grep used_memory_human | cut -d: -f2 | tr -d '\r')
        print_info "Memory usage: $MEM"

        # Get number of keys
        KEYS=$(redis-cli -p $REDIS_PORT DBSIZE | cut -d: -f2 | tr -d '\r')
        print_info "Total keys: $KEYS"

        # Get uptime
        UPTIME=$(redis-cli -p $REDIS_PORT INFO server | grep uptime_in_seconds | cut -d: -f2 | tr -d '\r')
        print_info "Uptime: ${UPTIME}s"
    else
        print_error "Redis is not running"
    fi
}

# Python integration test
test_python_integration() {
    print_header "Testing Python Integration"

    python3 << 'EOF'
import sys
try:
    import redis
    print("✓ redis-py package installed")

    # Test connection
    client = redis.Redis(host='localhost', port=6379, db=0)
    client.ping()
    print("✓ Connection successful")

    # Test operations
    client.set('shallowseek:python_test', 'success')
    value = client.get('shallowseek:python_test')
    assert value == b'success'
    print("✓ SET/GET operations successful")

    client.delete('shallowseek:python_test')
    print("✓ Python integration test passed!")

except ImportError:
    print("✗ redis-py not installed")
    print("  Install with: pip install redis")
    sys.exit(1)
except Exception as e:
    print(f"✗ Test failed: {e}")
    sys.exit(1)
EOF

    if [ $? -eq 0 ]; then
        print_success "Python integration test passed"
    else
        print_error "Python integration test failed"
        print_info "Install redis-py: pip install redis"
    fi
}

# Show usage
show_help() {
    cat << EOF
ShallowSeek Redis Setup Script

Usage:
  $0 [OPTIONS]

Options:
  --install         Install Redis (requires sudo)
  --configure       Configure Redis for ShallowSeek
  --start           Start Redis service
  --stop            Stop Redis service
  --restart         Restart Redis service
  --test            Test Redis connection
  --status          Show Redis status
  --test-python     Test Python integration
  --all             Install, configure, start, and test

  --port PORT       Redis port (default: 6379)
  --max-memory MB   Max memory in MB (default: 2048)
  --persistence     Enable persistence (default: off)

  --help            Show this help

Examples:
  # Quick setup (recommended for first time)
  $0 --all

  # Install and configure only
  $0 --install --configure

  # Start with custom settings
  $0 --configure --port 6380 --max-memory 4096 --start

  # Check if Redis is working
  $0 --status --test

For more information: https://github.com/shallowseek/shallowseek
EOF
}

# Parse arguments
DO_INSTALL=false
DO_CONFIGURE=false
DO_START=false
DO_STOP=false
DO_RESTART=false
DO_TEST=false
DO_STATUS=false
DO_TEST_PYTHON=false
DO_ALL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --install)
            DO_INSTALL=true
            shift
            ;;
        --configure)
            DO_CONFIGURE=true
            shift
            ;;
        --start)
            DO_START=true
            shift
            ;;
        --stop)
            DO_STOP=true
            shift
            ;;
        --restart)
            DO_RESTART=true
            shift
            ;;
        --test)
            DO_TEST=true
            shift
            ;;
        --status)
            DO_STATUS=true
            shift
            ;;
        --test-python)
            DO_TEST_PYTHON=true
            shift
            ;;
        --all)
            DO_ALL=true
            shift
            ;;
        --port)
            REDIS_PORT="$2"
            shift 2
            ;;
        --max-memory)
            REDIS_MAX_MEMORY="$2"
            shift 2
            ;;
        --persistence)
            ENABLE_PERSISTENCE=true
            shift
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Execute based on flags
if [ "$DO_ALL" = true ]; then
    install_redis
    configure_redis
    start_redis
    test_redis
    test_python_integration
    show_status
else
    [ "$DO_INSTALL" = true ] && install_redis
    [ "$DO_CONFIGURE" = true ] && configure_redis
    [ "$DO_STOP" = true ] && stop_redis
    [ "$DO_RESTART" = true ] && stop_redis && sleep 1
    [ "$DO_START" = true ] || [ "$DO_RESTART" = true ] && start_redis
    [ "$DO_TEST" = true ] && test_redis
    [ "$DO_TEST_PYTHON" = true ] && test_python_integration
    [ "$DO_STATUS" = true ] && show_status
fi

# If no options, show help
if [ "$DO_INSTALL" = false ] && [ "$DO_CONFIGURE" = false ] && \
   [ "$DO_START" = false ] && [ "$DO_STOP" = false ] && \
   [ "$DO_TEST" = false ] && [ "$DO_STATUS" = false ] && \
   [ "$DO_TEST_PYTHON" = false ] && [ "$DO_ALL" = false ]; then
    show_help
fi
